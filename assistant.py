"""Payment QA Assistant: retrieval from computed, synthetic payment evidence."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
import csv, json, argparse, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_DIR = ROOT / ".models"
SOURCE = "data/payment_attempts.csv"
MODEL_SHA256 = {
    "model.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
MODEL_FILES = {
    "tokenizer.json": "tokenizer.json",
    "model.onnx": "onnx/model_quint8_avx2.onnx",
}

@dataclass(frozen=True)
class Evidence:
    id: str
    title: str
    retrieval_text: str
    answer: str
    source: str

def load_records(path=ROOT / SOURCE):
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 4800 or len({r["attempt_id"] for r in rows}) != len(rows):
        raise ValueError("Expected the 4,800-row synthetic fixture with unique attempt IDs.")
    if any(r["status"] not in ("Successful","Failed","Pending") for r in rows):
        raise ValueError("Unexpected payment status.")
    for row in rows:
        row["response_ms"] = int(row["response_ms"])
        row["amount_zar_cents"] = int(row["amount_zar_cents"])
        if row["response_ms"] < 0 or row["amount_zar_cents"] < 0:
            raise ValueError("Negative amounts or response times are not permitted.")
    return rows

def pct(count, total):
    return f"{count / total * 100:.2f}%" if total else "not defined"

def stat(rows):
    c=Counter(r["status"] for r in rows)
    return dict(total=len(rows), success=c["Successful"], failed=c["Failed"],
                pending=c["Pending"], slow=sum(r["response_ms"]>2000 for r in rows),
                mismatches=sum(r["status"]=="Successful" and r["ledger_check"]=="Mismatch" for r in rows))

def build_evidence(rows):
    """Compute answers from CSV rows, then attach scopes and retrieval descriptions."""
    docs=[]
    def add(id,title,keys,answer,scope):
        docs.append(Evidence(id,title,title+". "+keys,answer,SOURCE+" | "+scope))
    totals=stat(rows); n=totals["total"]; s=totals["success"]; f=totals["failed"]; p=totals["pending"]
    add("volume","Total payment attempts","How many total payment attempts are present in the dataset? Count all unique records. Total volume, dataset size and time period.",
        f"The fixture contains {n:,} unique payment attempts (not unique customers), covering January to June 2026.",
        "All rows; count distinct attempt_id.")
    add("success","Payment success rate","What percentage of payment attempts were successful? How many completed successfully? Successful, approved and processed payments.",
        f"{s:,} of {n:,} attempts succeeded ({pct(s,n)}). Pending attempts remain in the denominator.",
        "All rows; status=Successful / all attempts.")
    add("failure","Payment failure rate","How many payment attempts failed overall? What proportion were unsuccessful? Failed or declined payments and overall failure percentage.",
        f"{f:,} of {n:,} attempts failed ({pct(f,n)}). Pending is not classified as failed.",
        "All rows; status=Failed / all attempts.")
    add("pending","Pending payments","unresolved outstanding in progress pending transaction status waiting incomplete",
        f"{p:,} attempts were pending ({pct(p,n)} of all attempts). Pending is separate from success and failure.",
        "All rows; status=Pending.")
    add("latency","Response-time SLA breaches","slow payment delay latency performance response time over two seconds threshold 2000 ms",
        f"{totals['slow']} of {n:,} attempts took more than 2,000 ms ({pct(totals['slow'],n)}). The threshold is illustrative, not a real SLA.",
        "All rows; response_ms > 2000.")
    add("ledger","Ledger reconciliation mismatches","reconciliation discrepancy exceptions ledger mismatch successful payment compared to posting settlement account mismatched",
        f"{totals['mismatches']} successful attempts have a ledger mismatch ({pct(totals['mismatches'],s)} of {s:,} successful attempts). These are reconciliation exceptions, not failed payments.",
        "Successful rows; ledger_check=Mismatch / status=Successful.")
    by_channel={ch:stat([r for r in rows if r["channel"]==ch]) for ch in sorted({r["channel"] for r in rows})}
    ranked=sorted(by_channel,key=lambda ch: by_channel[ch]["failed"]/by_channel[ch]["total"], reverse=True)
    lines=[f"{ch}: {pct(by_channel[ch]['failed'],by_channel[ch]['total'])} ({by_channel[ch]['failed']}/{by_channel[ch]['total']})" for ch in ranked]
    add("channel_ranking","Compare failure rates across channels","which channel worst highest lowest failure rate rank payment channels API mobile web branch compare failure",
        f"{ranked[0]} has the highest failure rate. "+ "; ".join(lines)+". Rates use each channel's own attempt count.",
        "Group by channel; status=Failed / channel attempt count.")
    for ch in by_channel:
        t=by_channel[ch]
        add("channel_"+ch.lower(),f"{ch} channel payment performance",
            f"What is the {ch} channel transaction status breakdown? How did {ch} perform? {ch} channel attempt volume, success, failure, pending, and response-time breaches.",
            f"{ch}: {t['total']:,} attempts; {t['success']:,} successful, {t['failed']} failed ({pct(t['failed'],t['total'])}), {t['pending']} pending; {t['slow']} response-time breaches.",
            f"channel={ch}; count status and response_ms > 2000.")
    months={m:stat([r for r in rows if r["attempt_date"].startswith(m)]) for m in sorted({r["attempt_date"][:7] for r in rows})}
    peak=max(months,key=lambda m:months[m]["failed"]/months[m]["total"])
    add("month_trend","Monthly failure trend","which month highest peak failures over time January February March April May June trend monthly percentage spike",
        "Monthly overall failure rates: "+"; ".join(f"{m}: {pct(t['failed'],t['total'])} ({t['failed']}/{t['total']})" for m,t in months.items())+f". {peak} had the highest overall failure rate.",
        "Group by YYYY-MM; failed / all attempts per month.")
    api=[r for r in rows if r["channel"]=="API"]
    may=stat([r for r in api if r["attempt_date"].startswith("2026-05")])
    other=stat([r for r in api if not r["attempt_date"].startswith("2026-05")])
    add("api_may","May API degradation","what happened API May 2026 incident outage deterioration compare other months API failures response times spike slow timeout root cause analysis",
        f"API in May: {may['failed']}/{may['total']} failed ({pct(may['failed'],may['total'])}), versus {other['failed']}/{other['total']} ({pct(other['failed'],other['total'])}) in other months. Breaches: {pct(may['slow'],may['total'])} vs {pct(other['slow'],other['total'])}. The deterioration was intentionally injected; the dataset cannot establish a real-world cause.",
        "channel=API; compare May vs other months; failure and latency denominators are API attempts in each period.")
    reasons=Counter(r["failure_reason"] for r in rows if r["status"]=="Failed")
    add("reason_ranking","Failure reason breakdown","why payment fails most common failure cause reasons validation rejected insufficient funds timeouts service unavailable breakdown",
        "Among failed attempts: "+"; ".join(f"{k}: {v} ({pct(v,f)} of failures)" for k,v in reasons.most_common())+". These are simulated reason codes, not proven root causes.",
        "status=Failed; group by failure_reason.")
    add("timeouts","Timeout failures","timed out timeout count percentage of failed payment timeout error",
        f"{reasons['Timeout']} failed attempts had the Timeout reason, or {pct(reasons['Timeout'],f)} of {f} failed attempts.",
        "status=Failed and failure_reason=Timeout.")
    add("qa_plan","QA investigation recommendations","what to test next regression plan priorities recommendations retry idempotency investigate API timeout ledger reconciliation tests",
        "Prioritise API timeout, retry/idempotency and failure handling scenarios in a controlled test environment. Reconcile successful ledger entries independently and monitor channel-level failure and latency rates. These are proposed tests, not proof of a production fault.",
        "Derived from API May comparison, timeout breakdown and ledger mismatch metrics.")
    add("provenance","About the dataset","where dataset from source real bank customer private employer date synthetic data simulated actual payment privacy dataset",
        "This is a fictional teaching dataset, generated deterministically with seed 20261224. It contains no African Bank, customer or live financial records. One row represents one payment attempt.",
        "data/DATA_SOURCE.md; fixture generator documented in the original data analytics portfolio.")
    return docs

class MiniLM:
    """Local quantized ONNX export. No model API, no remote Python code."""
    name="MiniLM (ONNX, CPU)"
    def __init__(self,model_dir=MODEL_DIR):
        from tokenizers import Tokenizer
        import onnxruntime as ort
        model_dir=Path(model_dir)
        if not all((model_dir/f).is_file() for f in MODEL_FILES):
            raise FileNotFoundError("Model files are missing. Run python download_model.py first.")
        for name, expected in MODEL_SHA256.items():
            if hashlib.sha256((model_dir/name).read_bytes()).hexdigest()!=expected:
                raise ValueError(f"Model file integrity check failed: {name}")
        self.tokenizer=Tokenizer.from_file(str(model_dir/"tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options=ort.SessionOptions()
        options.intra_op_num_threads=2
        self.session=ort.InferenceSession(str(model_dir/"model.onnx"),sess_options=options,providers=["CPUExecutionProvider"])
    def encode(self,texts):
        toks=self.tokenizer.encode_batch(list(texts))
        values={"input_ids":np.asarray([t.ids for t in toks],dtype=np.int64),
                "attention_mask":np.asarray([t.attention_mask for t in toks],dtype=np.int64),
                "token_type_ids":np.asarray([t.type_ids for t in toks],dtype=np.int64)}
        hidden=self.session.run(None,{p.name:values[p.name] for p in self.session.get_inputs()})[0]
        mask=values["attention_mask"][...,None].astype(np.float32)
        pooled=(hidden*mask).sum(1)/np.maximum(mask.sum(1),1)
        return pooled/np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-12)

class Assistant:
    def __init__(self,docs,encoder,threshold=.36):
        self.docs=docs; self.encoder=encoder; self.threshold=threshold
        self.matrix=encoder.encode([d.retrieval_text for d in docs])
    def search(self,question,k=3):
        if not isinstance(question,str) or not question.strip() or len(question)>500:
            raise ValueError("Enter a question from 1 to 500 characters.")
        v=self.encoder.encode([question.strip()])[0]
        scores=self.matrix@v
        indexes=np.argsort(-scores,kind="stable")[:min(k,len(self.docs))]
        return [{"id":self.docs[i].id,"title":self.docs[i].title,"answer":self.docs[i].answer,
                 "source":self.docs[i].source,"similarity":round(float(scores[i]),4)} for i in indexes]
    def ask(self,question):
        matches=self.search(question)
        top=matches[0]
        if top["similarity"]<self.threshold:
            return {"status":"no_match","answer":"I could not find a sufficiently relevant result in the supplied payment evidence. Ask about attempt counts, failure rates, latency, reconciliation or the May API incident.","source":None,"matches":matches,"model":self.encoder.name}
        return {"status":"retrieved","answer":top["answer"],"source":top["source"],"evidence_id":top["id"],"matches":matches,"model":self.encoder.name}

def make_assistant():
    return Assistant(build_evidence(load_records()),MiniLM())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("question",nargs="*");args=p.parse_args()
    engine=make_assistant()
    if args.question: print(json.dumps(engine.ask(" ".join(args.question)),indent=2))
    else:
        print("Payment QA Assistant | synthetic data only | type exit to stop")
        while True:
            q=input("\nQuestion: ").strip()
            if q.lower() in ("exit","quit"):break
            if not q:continue
            r=engine.ask(q);print(r["answer"])
            if r["source"]:print("Source:",r["source"])
if __name__=="__main__": main()
