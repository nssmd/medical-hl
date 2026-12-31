import torch

# The classes in the learning problem below are units of opportunity and
# units of false alarm exposure.  A fragment of an ICU stay can contribute
# either one, or neither.  Estimate their log density ratio, since the
# optimal alert set is a superlevel set of that ratio.
#
# Use a committee of confidence-rated decision trees. Within each member
# of the committee, repeatedly bring the two empirical distributions
# closer together by raking their masses within the cells of a new tree.
# Each adjustment is a closed form ratio of counts. There is no numerical
# optimization of parameters. Sampling clocks, tree shapes, and the amount
# of trust in a small leaf vary across members.

def _ratio(x, y):
    return x / y.clamp_min(0.01)


def _last(a, pos):
    return a.gather(2, (pos - 1).clamp_min(0).unsqueeze(2)).squeeze(2)


def _observed(a, pos):
    return _last(a, pos).masked_fill(pos == 0, float('nan'))


def _history(q):
    # Put hours along the fast axis. Fixed point summands keep feature
    # bin assignments identical for single queries and large batches.
    a = q.transpose(1, 2).contiguous()
    nan = float('nan')
    device = q.device
    t = torch.arange(1, 49, device=device)[None, None]
    obs = a[:, :34].isfinite()
    vals = a[:, :34].nan_to_num(0.).clamp(-10000., 100000.)
    stamp = obs * t
    pos = stamp.amax(2)
    first = (stamp + (~obs) * 49).amin(2)
    oldpos = (stamp * (stamp < pos[:, :, None])).amax(2)
    last = _observed(vals, pos)
    previous = _observed(vals, oldpos)
    gap = 48 - pos.float()
    nobs = obs.float().sum(2)
    day = obs[:, :, -24:].float().sum(2)
    count = obs[:, :, -6:].float().sum(2)

    # Clock time, time exposed to hospital care, and the available history.
    meta = a[:, 34:, -1]
    span = torch.isfinite(a[:, 39]).float().sum(1)
    icu = meta[:, 5].nan_to_num(0.).maximum(span)
    before = -meta[:, 4]
    hosp = icu + before
    start = (icu - span).clamp_min(0)
    elapsed = span.clamp_min(1.)
    hours = torch.minimum(icu, elapsed).clamp_min(1.)
    f = [meta, span, start, hosp, icu / hosp.clamp_min(1.),
         icu % 24, hosp % 24, before % 24,
         ((before + 12.) % 24), (hosp + 12.) % 24,
         (before - before.round()).abs()]
    # ICU entry, arrival in the record, and the start of sustained bedside
    # monitoring can have different origins. Preserve these distinctions.
    vstart = first[:, [0,1,3,4,6]].sort(1).values[:, 1]
    tactive = (49 - vstart).float()
    f += [tactive, (span - tactive), icu - tactive, hosp - tactive,
          (before + span), (span - 1.) % 24., (icu + 12.) % 24.,
          (before.abs() + 1.).log() / (icu + 1.).clamp_min(2.).log()]
    # Signals measured together vs fresh isolated tests. Hospital workflows
    # differ, so include proportions per hour, history-relative changes,
    # and coincidence of measurements as well as the raw intensities.
    m = obs.float()
    nv = m[:, :7].sum(1)
    nl = m[:, 8:].sum(1)
    na = m.sum(1)
    anyv = (nv > 0).float()
    anyl = (nl > 0).float()
    gas = m[:, 8] + m[:, 11] + m[:, 12] + m[:, 13]
    renal = m[:, 15] + m[:, 19] + m[:, 9] + m[:, 18] + m[:, 25]
    heme = m[:, 31] + m[:, 28] + m[:, 29] + m[:, 33]
    liver = m[:, 14] + m[:, 16] + m[:, 20] + m[:, 26]
    extra = m[:, 22] + m[:, 27] + m[:, 30] + m[:, 32]
    rare = liver + extra
    common = m[:, 19] + m[:, 31]
    bundle = (common >= 2).float()
    special = ((rare > 0) | (gas > 0)).float()
    broad = ((nl > 5) | (rare > 0)).float()
    group = torch.stack([na, nv, nl, anyv, anyl, (na == 0).float(),
                         (nv >= 6).float(), (nl >= 5).float(),
                         (nl >= 10).float(), (nl >= 15).float(),
                         gas, renal, heme, liver, extra, rare, common,
                         bundle, special, broad, m[:, 22], m[:, 31], m[:, 2],
                         m[:, 10], m[:, 21], m[:, 30],
                         (m[:, 31] > m[:, 19]).float(),
                         ((m[:, 22] > 0) | (m[:, 26] > 0)).float()], 1)
    g1 = group[:, :, -1]
    g3 = group[:, :, -3:].sum(2)
    g6 = group[:, :, -6:].sum(2)
    g12 = group[:, :, -12:].sum(2)
    g24 = group[:, :, -24:].sum(2)
    g48 = group.sum(2)
    ge = group > 0
    gp = (ge * t).amax(2)
    gp2 = (ge * (t < gp[:, :, None]) * t).amax(2)
    gf = torch.where(ge, t, 49).amin(2)
    # For hours lacking a prior day, use only elapsed hours in the
    # reference rates. Both increases and quiet periods can be revealing.
    recent = g6 / hours.clamp_max(6)[:, None]
    earlier = (g48 - g6) / (hours - 6).clamp_min(1)[:, None]
    f.extend([g1, g3, g6, g12, g24, g48, g48 / hours[:, None],
              (48 - gp).float(), (gp - gp2).float().masked_fill(gp2 == 0, nan),
              (gf + span[:, None] - 49.).masked_fill(gf == 49, nan),
              (recent - earlier).masked_fill(hours[:, None] <= 6, nan),
              (g3 + 1.) / (g24 + 2.)])
    # Work out how much of the current draw looks like a daily routine.
    # Test recurrence at lag 24, allowing the morning round to move 2h.
    cur = obs[:, 8:, -5:].any(2)
    prevday = obs[:, 8:, -31:-22].any(2)
    unusual = cur & ~prevday
    earlylab = obs[:, 8:, :-5].any(2)
    cur1 = obs[:, 8:, -1]
    intensity = m[:, 8:].sum(2)
    oldlab = (obs[:, 8:, -14:-5]).any(2)
    for z in [cur, cur1, unusual, cur & prevday, cur & ~earlylab, cur & oldlab,
              prevday & ~cur, cur1 & ~earlylab, intensity >= 2,
              intensity >= 3, earlylab, prevday]:
        f.append(z.float().sum(1))
    f.extend([(cur.float() * 10000. / (1 + intensity)).round().sum(1),
              (g48[:, 2] + 1) / (g48[:, 1] + 4),
              (g6[:, 2] + 1.) / (g6[:, 1] + 4.),
              (g6[:, 2] + 1.) / (g6[:, 4] + 1.),
              (g24[:, 2] + 1.) / (g24[:, 4] + 1.),
              (g24[:, 15] + 1.) / (g24[:, 2] + 4.),
              (g24[:, 10] + 1.) / (g24[:, 2] + 4.)])
    for window in (6, 24, 48):
        di = group[:, [0,1,2,10,15,16,19], -window:]
        f.append(di.amax(2))
        f.append((di > 0).sum(2).float())
    # Duration without a vital sign, initial delay to proper monitoring,
    # and gaps between inpatient assessments.
    seen = torch.stack([na > 0, nv > 0, nv >= 4, nv >= 6,
                        nl > 0, nl > 4, nl > 10, rare > 0], 1)
    where = seen * t
    carried = where.cummax(2).values
    lastgap = (t - carried) * (carried > 0)
    f += [(48 - where.amax(2)).float(), lastgap.amax(2).float(),
          lastgap[:, :, -8:].amax(2).float(), (seen[:, :, -8:]).sum(2).float()]
    # Detect off-schedule workups relative to this patient's own history.
    # Collapse related tests into panel events first. This way a lab draw
    # can be recognized even when only fragments are transmitted.
    panel = torch.stack([(heme > 0) & (renal > 0), heme > 0, renal > 0,
                         gas > 0, rare > 0, (gas + rare) > 0, nl > 1,
                         (m[:, 22] + m[:, 31]) > 0], 1)
    pt = panel * t
    end = pt.amax(2)
    # Don't call separately charted items from a single draw a repeat.
    earlier_end = (pt * (t < end.unsqueeze(2) - 2)).amax(2)
    began = torch.where(panel, t, 49).amin(2)
    since = (48 - end).float()
    cycle = (end - earlier_end).float().masked_fill(earlier_end == 0, nan)
    f += [since, (49 - began).float(), (began - vstart[:, None]).float(),
          cycle, (cycle - 24.).abs(), since + (cycle - 24.).abs(),
          ((panel & (t <= vstart[:, None, None] + 4)).sum(2)).float()]
    # Look across the entire recent shift for new labs. Repeats of
    # uncommon studies and appearance after a quiet spell are stronger
    # evidence than a single measurement on admission.
    lp = pos[:, 8:]
    lf = first[:, 8:]
    ld = lp - oldpos[:, 8:]
    recentlab = lp >= 43
    for indicator in [recentlab & (lf > vstart[:, None] + 4),
                      recentlab & (lf == lp),
                      recentlab & (lf < lp) & (ld < 18),
                      recentlab & (lf < lp) & (ld > 27),
                      recentlab & (lf < lp) & ((ld - 24).abs() <= 3)]:
        f += [indicator.float().sum(1),
              indicator[:, [0,3,4,6,12,14,18,19,22,23,24]].float().sum(1)]
    # Trends in individual assays. Missing last/previous values are left
    # missing, an explicit bin in the trees, never a physiological zero.
    f += [last, gap, nobs, day, count, last - previous,
          (pos - oldpos).float().masked_fill(oldpos == 0, nan),
          (first + span[:, None] - 49.).masked_fill(first == 49, nan)]
    key = [0,1,2,3,4,5,6,8,10,11,15,19,21,22,25,26,28,29,30,31,33]
    firstval = _observed(vals, first.clamp_max(48)).masked_fill(first > 48, nan)
    f += [firstval[:, key], (last - firstval)[:, key]]
    # Duplicate some assay information in a context where it is not
    # interchangeable with routine testing immediately on admission.
    # An isolated change in scheduling against the patient's own usual
    # cadence can be more informative than the unconditioned panel size.
    nfollow = obs[:, 8:, -6:].any(2).float()
    today = obs[:, 8:, -18:-6].any(2).float()
    yesterday = obs[:, 8:, -42:-18].any(2).float()
    repeat = ((today + yesterday) > 0).float()
    for overlap in [today, yesterday, repeat]:
        common_draw = (overlap * nfollow).sum(1)
        added = ((1. - overlap) * nfollow).sum(1)
        omitted = ((1. - nfollow) * overlap).sum(1)
        f += [added, omitted, (1. + added) / (1. + common_draw),
              (1. + common_draw) / (1. + added + omitted)]
    # Compare testing between siblings on a panel. A new or repeated
    # isolated lactate order can precede a broad new draw.
    for i, j in [(22,31), (22,11), (22,19), (31,19), (31,29), (30,31),
                 (26,19), (2,0), (2,31), (10,0)]:
        f.append((gap[:, i] - gap[:, j]).clamp(-24, 24))
        f.append((day[:, i] + 1.) / (day[:, j] + 1.))
    # Relative indicators of organ impairment. Truncate values only
    # within composites, keeping the original result as its own feature.
    spo = last[:, 1].clamp(40, 100)
    oxygen = last[:, 10]
    oxygen = torch.where(oxygen > 1.01, oxygen * 0.01, oxygen).clamp(.21, 1.)
    urea = last[:, 15]
    creat = last[:, 19]
    bili = last[:, 26]
    plate = last[:, 33]
    white = last[:, 31]
    lact = last[:, 22]
    lowplate = (plate < 150).float() + (plate < 100) + (plate < 50) + (plate < 20)
    highcreat = (creat >= 1.2).float() + (creat >= 2.) + (creat >= 3.5) + (creat >= 5.)
    highbili = (bili >= 1.2).float() + (bili >= 2.) + (bili >= 6.) + (bili >= 12.)
    hypox = (spo / oxygen < 315.).float() + (spo / oxygen < 235.) + (spo / oxygen < 150.)
    burden = highcreat + lowplate + highbili + hypox
    inflammation = (white - 8.).abs() + 0.6 * (white - 8.).clamp_max(0.).abs()
    flags = ((white > 12) | (white < 4)).float()
    abnorm = (flags + (lact > 2.) + (last[:, 11] < 7.30)
              + (last[:, 8] < -3.) + (urea > 30.) + (last[:, 30] > 40.))
    f.extend([burden, burden + abnorm, abnorm, spo / oxygen,
              _ratio(urea, creat), _ratio(plate, white), inflammation,
              _ratio(last[:, 18], last[:, 9]), (last[:, 11] - 7.4).abs(),
              (last[:, 21] - 115.).abs(), (last[:, 25] - 4.).abs(),
              (creat - firstval[:, 19]) / firstval[:, 19].clamp_min(.3)])
    # Organ dysfunction may be chronic. Contrast the latest lab picture
    # with the best status previously observed in this window. Cap the
    # contribution of a single extreme value. Missing labs provide no
    # evidence for a change.
    labs = [15,19,22,26,30,31,33,11,8]
    direction = vals.new_tensor([1,1,1,1,1,1,-1,-1,-1])
    scale = vals.new_tensor([15.,.45,1.5,1.,15.,4.,60.,.08,4.])
    oldlabval = vals[:, labs] * direction[None, :, None]
    bestlab = oldlabval.masked_fill(~obs[:, labs], 1.e6).amin(2)
    change = ((last[:, labs] * direction - bestlab) / scale).clamp(0.,3.)
    # Fixed point makes these sums independent of batch size.
    change = (100. * change.nan_to_num(0.)).round()
    acute = change.sum(1)
    f += [change, acute, change[:,[1,3,6]].sum(1), change[:,[2,7,8]].sum(1),
          acute + 100. * burden, (change > 70).float().sum(1)]
    # Carry vital signs only across small gaps for paired measurements.
    vp = stamp[:, :7].cummax(2).values
    avail = (vp > 0) & (vp + 4 >= t)
    vc = vals[:, :7].gather(2, (vp - 1).clamp_min(0)).masked_fill(~avail, nan)
    hr, sat, temp, sbp, mbp, dbp, rr = vc.unbind(1)
    pulse = hr / sbp.clamp_min(45.)
    pp = sbp - dbp
    mod = hr / mbp.clamp_min(30.)
    rrload = rr * (110 - sat.clamp(55, 100))
    demand = rr * pulse
    # Cut points for simple syndrome summaries. Avoid counting a missing
    # value as either an extreme high or low value.
    sir = ((hr > 90).float() + (rr > 20) + (temp > 38) + (temp < 36))
    warning = ((sbp <= 100).float() + (rr >= 22) + (mbp < 65)
              + (hr > 110) + (temp > 38) + (temp < 36) + (sat < 93))
    severity = ((rr - 17.).nan_to_num(0.) / 6.).clamp(-.7, 4.)
    severity = severity + ((hr - 85.).nan_to_num(0.) / 25.).clamp(-.7, 4.)
    severity = severity + ((70. - mbp).nan_to_num(0.) / 15.).clamp(-.9, 4.)
    severity = severity + ((95. - sat).nan_to_num(0.) / 4.).clamp(-.5, 4.)
    severity = severity + ((temp - 36.9).abs().nan_to_num(0.) / 1.1).clamp(0., 3.)
    stress = torch.stack([pulse, pp, mod, rrload, demand, sir, warning, severity], 1)
    stress = stress.masked_fill((~avail.any(1))[:, None], nan)
    # Summaries emphasize persistent illness as well as deterioration.
    vitals = torch.cat([a[:, :7], stress], 1)
    vok = vitals.isfinite()
    vx = (vitals.nan_to_num(0.).clamp(-1000.,1000.) * 100.).round()
    def stats(s, e=48):
        z = vx[:, :, s:e]
        o = vok[:, :, s:e]
        n = o.float().sum(2)
        safe = n.clamp_min(1.)
        mean = (z.sum(2) / safe).masked_fill(n == 0, nan)
        # Integer squares in double precision, then a single conversion.
        square = z.double().square().sum(2).float() / safe
        std = ((square - mean.square()).clamp_min(0.)).sqrt() * .01
        low = z.masked_fill(~o, 200000.).amin(2).masked_fill(n == 0, nan) * .01
        high = z.masked_fill(~o, -200000.).amax(2).masked_fill(n == 0, nan) * .01
        return mean * .01, low, high, std.masked_fill(n < 2, nan)
    m3, l3, h3, s3 = stats(45)
    m8, l8, h8, s8 = stats(40)
    m24, l24, h24, s24 = stats(24)
    mall, lall, hall, sall = stats(0)
    base, lb, hb, sb = stats(0,42)
    five, _, _, _ = stats(37,45)
    old, _, _, _ = stats(12,36)
    top = torch.cat([last[:, :7], stress[:, :, -1]], 1)
    f.extend([stress[:, :, -1], m3, l3, h3, s3[:, :7], m8, l8, h8, s8,
              m24, l24, h24, s24, mall, lall, hall, sall,
              h8 - l8, h24 - l24, m3 - five, m8 - old,
              top - m8, top - m24, top - mall,
              m3 - base, m8 - base, h3 - hb, l3 - lb,
              (m3 - base) / (sb + .25), s8 - sb])
    # Count sustained alerts independent of how many hours charting
    # lasted. Use both wall-clock time and the fraction of observed time.
    bad = torch.stack([temp > 38, temp >= 37.5, temp < 36, hr > 90, hr > 110,
                       rr >= 22, rr > 26, mbp < 65, sbp <= 100, sat < 93,
                       sir >= 2, warning >= 2, pulse >= .9, severity > 2.], 1)
    tbad = (bad * t).amax(2)
    firstbad = torch.where(bad, t, 49).amin(2)
    f += [(48 - tbad).float(), (48 - firstbad).float()]
    for w in (6, 24, 48):
        bv = bad[:, :, -w:].float().sum(2)
        f += [bv, bv / hours.clamp_max(w)[:, None]]
    # Independent changes in temperature and circulatory stress are
    # especially interesting when they are simultaneous. Aggregate both
    # rising and falling temperature, and look for adverse shifts against
    # the baseline as soon as enough history has accumulated.
    for now, then in [(m3, five), (m8, base), (m3, mall)]:
        delta = now - then
        hr_rise = delta[:, 0] / 15.
        new_fever = delta[:, 2]
        tachypnoea = delta[:, 6] / 4.
        hypotension = -delta[:, 4] / 12.
        desat = -delta[:, 1] / 3.
        circulatory = hr_rise + hypotension
        airway = tachypnoea + desat
        change = hr_rise + tachypnoea + new_fever
        f.extend([circulatory, airway, change, change + hypotension,
                  circulatory + airway + new_fever.abs(), new_fever + hr_rise,
                  delta[:, 7] + new_fever / 4.,
                  hr_rise * new_fever.sign(), delta[:, 0] - delta[:, 2] * 10.])
    # Estimate a within-stay response from temperature, heart rate and
    # ventilation. Back off to mild population reference levels if a
    # baseline is unavailable. A missed chart no longer invalidates an
    # entire interaction. Emphasize new deterioration over chronic stress.
    for now, then in [(m3, base), (m8, old)]:
        tr = (now[:, 2] - then[:, 2].nan_to_num(36.9)).nan_to_num(0.).clamp(-2., 2.)
        pr = ((now[:, 0] - then[:, 0].nan_to_num(85.)) / 18.).nan_to_num(0.).clamp(-2., 3.)
        br = ((now[:, 6] - then[:, 6].nan_to_num(19.)) / 5.).nan_to_num(0.).clamp(-2., 3.)
        dr = ((then[:, 4].nan_to_num(78.) - now[:, 4]) / 14.).nan_to_num(0.).clamp(-2., 3.)
        tf = (last[:, 2] - 37.15).nan_to_num(0.).clamp(-1., 3.)
        pf = ((now[:, 0] - 90.) / 23.).nan_to_num(0.).clamp(-1., 3.)
        bf = ((now[:, 6] - 20.) / 6.).nan_to_num(0.).clamp(-1., 3.)
        fever = tf * 1.5 + pf + bf
        growing = tr * 1.5 + pr + br
        combined = fever + .8 * growing
        f += [fever, growing, combined, combined + dr, combined + 1.5 * flags,
              combined + .007 * acute, tr + tf, tf + .6 * pf, tf + .6 * bf,
              fever + .5 * abnorm, fever + .4 * burden, pr + dr + br,
              fever + tr.abs() + pr + br + dr,
              combined - .4 * since[:, 5].clamp_max(10.),
              combined - .4 * gap[:, 22].clamp_max(10.)]
    # Crosses between lab evidence and the bedside picture.
    vit = m8
    f += [burden + warning[:, -1], burden + severity[:, -1],
          abnorm + severity[:, -1], flags + sir[:, -1],
          flags + h8[:, 12], (h8[:, 2] - 37.) + flags,
          (h8[:, 2] - 37.) + inflammation / 10.,
          _ratio(vit[:, 0], vit[:, 3]), _ratio(vit[:, 0], vit[:, 4]),
          vit[:, 6] * vit[:, 0], _ratio(vit[:, 6], vit[:, 1]),
          lact * vit[:, 7], vit[:, 7] * meta[:, 0],
          (vit[:, 2] - 36.8).abs(), (top[:, 2] - 36.8).abs(),
          vit[:, 0] - (vit[:, 2] - 37.) * 10.,
          h8[:, 2] - l24[:, 2], h3[:, 2] - m24[:, 2],
          (h8[:, 2] - 37.) * 1.8 + (vit[:, 6] - 18.) * .17
          + (vit[:, 0] - 80.) * .04,
          ((h8[:, 2] - 37.) * 1.6 + (h8[:, 0] - 90.) * .03
           + (h8[:, 6] - 20.) * .12 + flags)]
    return torch.cat([v if v.ndim == 2 else v[:, None] for v in f], 1)


def _rows(x, age, rows):
    lag = torch.arange(47, -1, -1, device=x.device)
    idx = (rows[:, None] - lag).clamp_min(0)
    windows = x[idx]
    windows.masked_fill_(lag[None, :, None] > age[rows, None, None], float('nan'))
    return _history(windows)


def _cuts(x, age):
    # Approximate equal-mass bins *among measured values*. Put NaN in
    # its own bin even for an assay ordered only once in a hundred stays.
    device = x.device
    take = torch.randperm(len(x), device=device)[:12288]
    sample = torch.cat([_rows(x, age, ids).t() for ids in take.split(1536)], 1)
    size = sample.isfinite().sum(1, keepdim=True)
    quant = torch.tensor([0., .003, .009, .018, .032, .052, .08, .11, .145,
                          .18, .22, .26, .30, .345, .39, .44, .49, .54, .59,
                          .64, .69, .74, .79, .835, .875, .91, .94, .966, .985,
                          .995, 1.], device=device)
    rank = ((size - 1).clamp_min(0) * quant[None]).round().long()
    border = sample.nan_to_num(1.e20, 1.e20, 1.e20).sort(1).values.gather(1, rank)
    # Bin zero remains reserved for missing data. Keep resolution in the
    # first few hours and near multiples of a day, even in a long tail.
    border[5, 1:] = border.new_tensor([2,3,4,5,6,7,8,9,10,11,12,14,16,18,20,22,24,
                                       26,28,32,36,40,44,48,54,60,72,96,120,168])
    border[:, 0] = -1.e15
    return border.contiguous()


def _bin(data, border):
    v = data.t().contiguous().nan_to_num(-1.e20, -1.e20, -1.e20)
    return torch.searchsorted(border, v, right=True, out_int32=True).byte()


def _statistics(x, features, branch, labelbit, mass, width, stripes):
    # Histogram in [variable, node, class, bin] order. Each example
    # contributes to just one class, so fold the class into the address.
    # Stripe destinations to avoid contention for the missing-value bin.
    address = branch * 64 + labelbit
    ids = (x.index_select(0, features) + address).view(features.numel(), -1, stripes)
    weight = mass.view(1, -1, stripes).expand_as(ids)
    dst = mass.new_zeros((features.numel(), 64 * width, stripes))
    dst.scatter_add_(1, ids, weight)
    return dst.sum(2).view(features.numel(), width, 2, 32).cumsum(3)


def _split(hist, features, imbalance, penalty):
    # Weighted reduction in Gini impurity. The denominators have
    # pseudocounts to counter the large sampling noise in rare classes.
    # Compare all cut points in one pass. The no-split option uses bin 31.
    pn = hist[:, :, 0]
    nn = hist[:, :, 1]
    p = pn[:, :, -1:]
    n = nn[:, :, -1:]
    # Each threshold competes with an alternative in which all missing
    # observations join its right child. Encode that direction in bit 5.
    pn = torch.cat([pn, (pn - pn[:, :, :1]).clamp_min(0.)], 2)
    nn = torch.cat([nn, (nn - nn[:, :, :1]).clamp_min(0.)], 2)
    left = pn + imbalance * nn
    right = (p + imbalance * n - left).clamp_min(0.)
    diff = pn * n - nn * p
    quality = diff.square() / ((left + penalty) * (right + penalty))
    quality.masked_fill_((left < penalty) | (right < penalty), -1.)
    quality[:, :, 31] = 0.
    value, cut = quality.max(2)
    best = value.argmax(0)
    row = torch.arange(best.numel(), device=best.device)
    return features[best], cut[best, row], best, row


def _member(x, gain, sepsis, age, nt, depth, stride, nc, rate, smooth, kind):
    d, n = x.shape
    device = x.device
    # Random-phase temporal thinning. Adjacent hours in one ICU stay
    # should not behave like independent evidence for a tiny tree leaf.
    indices = torch.arange(n, device=device)
    starts = indices - age
    offset = torch.randint(stride, (n,), device=device)[starts]
    keep = ((age + offset) % stride == 0)
    if n < 4096:
        keep = indices >= 0
    rows = indices[keep]
    stripes = 64 if len(rows) >= 4096 else 1
    rows = rows[:(len(rows) // stripes) * stripes]
    # Match class-weighted density bands, varying the width of the
    # positive window slightly. Never treat a cost-free hour as a control.
    opportunity = gain[rows].clamp_min(0.)
    if kind == 1:
        opportunity = opportunity.pow(.70)
    if kind == 2:
        opportunity = opportunity * .9 + .1 * sepsis[rows]
    if kind == 3:
        opportunity = opportunity.pow(1.25)
    exposure = (-gain[rows]).clamp_min(0.) * 20.
    cls = (exposure > 0).long() * 32
    z = x.index_select(1, rows).contiguous()
    k = rows.numel()
    local = torch.arange(k, device=device)
    # Stratified feature subsampling includes a chance to revisit the time
    # in the ICU, a shared confounder of many clinical measurements.
    width = 1 << depth
    columns = torch.empty((nt, width - 1), device=device, dtype=torch.long)
    bins = torch.empty_like(columns, dtype=torch.uint8)
    votes = torch.empty((nt, width), device=device)
    logits = torch.zeros(k, device=device)
    candidates = torch.rand((nt, depth, d), device=device)
    candidates[:, :, :9] *= .34
    candidates[:, :, 5:7] *= .45
    candidates[:, :, 15:19] *= .60
    candidates[:, :, -51:] *= .72
    samples = candidates.topk(nc, dim=2, largest=False, sorted=False).indices
    del candidates
    # A modest effective prior prevalence puts split resolution in the
    # region where a decision could change the alert set.
    beta = (3.2, 1.6, 4.5, 2.4)[kind]
    units = (8000. / stride)
    for tree in range(nt):
        # Multiplicative balancing upweights either kind of mistake.
        # Relative weights within classes matter, global offsets do not.
        jitter = torch.rand_like(logits) * 1.45 + .275
        balance = (.5 * logits).clamp(-2.7, 2.7).exp()
        posmass = opportunity * jitter / balance
        negmass = exposure * jitter * balance
        posmass = posmass * (units / posmass.sum().clamp_min(1.e-6))
        negmass = negmass * (units / negmass.sum().clamp_min(1.e-6))
        mass = posmass + negmass
        node = torch.zeros_like(rows)
        for level in range(depth):
            w = 1 << level
            subset = samples[tree, level]
            hist = _statistics(z, subset, node, cls, mass, w, stripes)
            feature, cut, best, row = _split(hist, subset, beta, smooth * 2.2)
            columns[tree, w-1:2*w-1] = feature
            bins[tree, w-1:2*w-1] = cut
            reading, cutval = z[feature[node], local], cut[node]
            node = node * 2 + ((reading > (cutval & 31)) | ((reading == 0) & (cutval >= 32)))
        # The final histogram already contains the class masses of both
        # children. Stabilize the local odds by common pseudocounts.
        chosen = hist[best, row]
        a = (chosen[row, :, cut & 31] - (cut[:, None] >= 32) * chosen[:, :, 0]).clamp_min(0.)
        b = (chosen[:, :, -1] - a).clamp_min(0.)
        p_leaf, n_leaf = torch.stack((a, b), dim=1).reshape(width, 2).unbind(1)
        confidence = ((p_leaf + smooth) / (n_leaf + smooth)).log()
        vote = confidence.clamp(-1.8, 1.8) * rate
        votes[tree] = vote
        logits += vote[node]
    return columns, bins, votes


def _sparse(x, starts, scale):
    # Model a family of changes in how an ICU sends information. Rates
    # are shared within a stay but can differ between bedside measurements
    # and central lab reporting. Include both missing cells and correlated
    # holes: missing hours of charting, draws, or whole tests. Recompute
    # every history from the damaged stream, including all trend features.
    n = len(x)
    device = x.device
    result = x.clone()
    profile = torch.rand((n, 6), device=device)[starts] * scale
    for lo, hi, j in [(0, 8, 0), (8, 34, 3)]:
        drop = torch.rand((n, hi-lo), device=device) < (.04 + .42 * profile[:, j:j+1])
        # A few channels such as HR or O2Sat are rarely absent for the
        # entire admission, so use lighter channel masking for the vitals.
        missing_channel = torch.rand((n, hi-lo), device=device)[starts]
        drop |= missing_channel < ((.05 if lo == 0 else .26) * profile[:, j+1:j+2])
        drop |= torch.rand((n, 1), device=device) < (.18 * profile[:, j+2:j+3])
        result[:, lo:hi].masked_fill_(drop, float('nan'))
    return result


def fit(x, y):
    age = y[:, 2].long()
    border = _cuts(x, age)
    device = x.device
    data = torch.empty((len(border), len(x)), device=device, dtype=torch.uint8)
    indices = torch.arange(len(x), device=device)
    starts = indices - age
    cohort = torch.rand(len(x), device=device)[starts]
    models = []
    # First establish a committee on the original records. Progressively
    # replace random whole stays with sparse versions and train additional
    # members on each mixture. Only one binned training table is resident.
    # Schedules: rounds, depth, stride, variables, damping, prior, window.
    phases = [
        [(248, 3, 4, 66, .110, 6., 0),
         (194, 4, 4, 46, .097, 6., 1),
         (224, 4, 3, 44, .095, 7., 0)],
        [(235, 3, 4, 62, .120, 5., 3),
         (212, 4, 4, 47, .096, 5., 2),
         (173, 5, 5, 38, .088, 4., 1),
         (265, 3, 3, 51, .115, 7., 0),
         (203, 4, 4, 56, .098, 6., 0)],
        [(235, 3, 5, 58, .113, 5., 1),
         (185, 4, 3, 43, .108, 8., 0),
         (211, 4, 4, 46, .098, 5., 3),
         (252, 3, 4, 65, .112, 5., 0)]]
    for stage, schedules in enumerate(phases):
        if stage == 0:
            stream = x
            selected = indices
        elif stage == 1:
            stream = _sparse(x, starts, .90)
            selected = indices[cohort < .48]
        else:
            stream = _sparse(x, starts, 1.26)
            selected = indices[(cohort >= .48) & (cohort < .86)]
        for rows in selected.split(1792):
            if rows.numel():
                data[:, rows] = _bin(_rows(stream, age, rows), border)
        del stream
        for schedule in schedules:
            models.append(_member(data, y[:, 1], y[:, 0], age, *schedule))
    return border, models


def predict(q, state):
    border, models = state
    z = _bin(_history(q), border)
    result = q.new_zeros(len(q))
    local = torch.arange(len(q), device=q.device)[:, None]
    # Traverse all rules of one member concurrently. Tree arrays are
    # immutable and every row's route is independent of all other rows.
    for features, cut, votes in models:
        trees = torch.arange(len(votes), device=q.device)[None]
        depth = votes.shape[1].bit_length() - 1
        node = torch.zeros((len(q), len(votes)), dtype=torch.long, device=q.device)
        for level in range(depth):
            address = node + (1 << level) - 1
            f = features[trees, address]
            v = cut[trees, address]
            reading = z[f, local]
            node = node * 2 + ((reading > (v & 31)) | ((reading == 0) & (v >= 32)))
        result += votes[trees, node].double().sum(1).float()
    return result / len(models)
