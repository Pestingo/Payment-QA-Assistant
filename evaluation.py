"""Small manually labelled retrieval benchmark. Report measured results, not claims of general accuracy."""
from assistant import make_assistant
import json
from pathlib import Path

CASES = [
 ("How many payment attempts are in this dataset?", "volume"),
 ("What proportion of attempts completed successfully?", "success"),
 ("How many transactions were unsuccessful overall?", "failure"),
 ("How many payments are still awaiting completion?", "pending"),
 ("How many payments exceeded the two-second response limit?", "latency"),
 ("Were there any reconciliation discrepancies in successful payments?", "ledger"),
 ("Which payment channel had the highest failure rate?", "channel_ranking"),
 ("Show me Mobile channel payment performance.", "channel_mobile"),
 ("Show me the transaction status breakdown for Web.", "channel_web"),
 ("How did the Branch channel perform?", "channel_branch"),
 ("How many transactions went through the API channel?", "channel_api"),
 ("Which month had the worst overall failure rate?", "month_trend"),
 ("What happened to API performance during May compared to other months?", "api_may"),
 ("What are the most common reasons payments were rejected?", "reason_ranking"),
 ("How many of the failures were caused by timeout?", "timeouts"),
 ("What regression scenarios should the QA team prioritise?", "qa_plan"),
 ("Is this data from an actual bank and does it contain customer records?", "provenance"),
 ("Tell me a recipe for chocolate cake.", None),
 ("Who won the football World Cup?", None),
 ("What's the weather forecast for tomorrow?", None),
 ("Explain the life cycle of a butterfly.", None),
 ("Write a poem about a mountain.", None),
]
def evaluate(engine):
    records=[]
    for q,expect in CASES:
        r=engine.ask(q); ids=[m["id"] for m in r["matches"]]
        predicted=r.get("evidence_id")
        records.append({"query":q,"expected":expect,"returned":predicted,"top_3":ids,
                        "similarity":r["matches"][0]["similarity"],"top1_pass":expect==predicted,
                        "top3_pass":expect in ids if expect else predicted is None})
    inside=[r for r in records if r["expected"] is not None]
    outside=[r for r in records if r["expected"] is None]
    return {"model":engine.encoder.name,"threshold":engine.threshold,
            "in_scope_top1":sum(r["top1_pass"] for r in inside),"in_scope_top3":sum(r["top3_pass"] for r in inside),
            "in_scope_total":len(inside),"out_of_scope_rejected":sum(r["top1_pass"] for r in outside),
            "out_of_scope_total":len(outside),"cases":records}
if __name__=="__main__":
    results=evaluate(make_assistant())
    Path("evaluation_results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    print({k:v for k,v in results.items() if k!="cases"})
    for r in results["cases"]:
        print("PASS" if r["top1_pass"] else "MISS",r["similarity"],r["expected"],"->",r["returned"],r["query"])
