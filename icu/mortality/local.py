"""Local research inference for one stream and one fixed GPU. Do not share fitted state."""
import torch
import predictor

class LocalScorer:
    """Use one instance per serial request stream. Graph output buffers are reused."""
    @torch.no_grad()
    def __init__(self, x, y):
        if not x.is_cuda or x.dtype != torch.float32 or tuple(x.shape[1:]) != (41,48,5):
            raise ValueError("Expected CUDA float32 histories shaped (N,41,48,5)")
        if y.device != x.device or y.shape != (len(x),) or y.dtype != torch.int64:
            raise ValueError("Expected binary int64 targets on the same GPU")
        if not torch.equal(torch.unique(y),torch.tensor([0,1],device=y.device)):
            raise ValueError("Both classes must be present")
        self.device=x.device
        with torch.cuda.device(x.device):
            self.state=predictor.prepare_inference(predictor.fit(x,y))
            self.slot=torch.empty_like(x[:1])
            self.slot.copy_(x[:1])
            stream=torch.cuda.Stream(device=x.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):
                    predictor.score_batch(self.slot,self.state)
                self.graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph,stream=stream):
                    self.output=predictor.score_batch(self.slot,self.state)
                self.graph.replay()
                torch.testing.assert_close(self.output,predictor.score_batch(self.slot,self.state),rtol=1e-4,atol=2e-5)
            torch.cuda.current_stream().wait_stream(stream)

    @torch.no_grad()
    def score(self,q):
        """Return one uncalibrated score per stay. Single-query calls use graph replay."""
        if q.device!=self.device or q.dtype!=torch.float32 or tuple(q.shape[1:])!=(41,48,5) or not len(q):
            raise ValueError("Expected CUDA float32 query histories on the fitted GPU")
        if len(q)>1:
            return predictor.score_batch(q,self.state)
        with torch.cuda.device(self.device):
            self.slot.copy_(q)
            self.graph.replay()
            return self.output.clone()
