import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';
import { chromium } from "playwright";
const target = "teaser";
const browser = await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN||undefined});
try{
 const svg=fs.readFileSync(target+'.svg','utf8')
 if (svg.match(/<script|onload=|javascript:|<foreignObject|<iframe|<use |http[s]?:\/\/(?!www.w3.org)/i))throw Error('Non-local content')
 const html='<!doctype html><html lang="en"><meta charset="utf-8"><title>Does Time Series Classification Need Neural Networks?</title><meta name="author" content="Zimo Wen and Yifei Shen"><style>@page{size:1920px 1080px;margin:0}body{margin:0;-webkit-print-color-adjust:exact}svg{display:block}</style>'+svg+'</html>';
 fs.writeFileSync(target+'.html',html);
 const page=await browser.newPage({viewport:{width:1920,height:1080},deviceScaleFactor:2});
 await page.goto(pathToFileURL(resolve(target+'.html')).href)
 await page.evaluate(async()=>{await document.fonts.ready;await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))});
 const bounds=await page.evaluate(()=>[...document.querySelectorAll('svg text')].map(e=>{const b=e.getBoundingClientRect();return [e.textContent.slice(0,22),...[b.left,b.top,b.right,b.bottom].map(Math.round)]}));
 console.log(bounds)
 await page.screenshot({path:target+'.png'})
 await page.pdf({path:target+'.pdf',printBackground:true,preferCSSPageSize:true});
 fs.writeFileSync(target+'-embedded.svg',svg.replace('href="heart.png"','href="data:image/png;base64,'+fs.readFileSync('heart.png').toString('base64')+'"'))
}finally{await browser.close()}
