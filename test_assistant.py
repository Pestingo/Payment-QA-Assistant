import unittest, json
from assistant import load_records, stat, build_evidence, make_assistant

class PaymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=load_records()
        cls.assistant=make_assistant()

    def test_reconciliation(self):
        self.assertEqual(stat(self.rows), {"total":4800,"success":4486,"failed":233,"pending":81,"slow":176,"mismatches":17})
    def test_may_api(self):
        may=[r for r in self.rows if r["channel"]=="API" and r["attempt_date"].startswith("2026-05")]
        self.assertEqual((len(may),stat(may)["failed"],stat(may)["slow"]),(132,28,109))
    def test_embeddings(self):
        self.assertEqual(self.assistant.matrix.shape,(17,384))
    def test_answer_cites_source(self):
        r=self.assistant.ask("What happened to the API in May?")
        self.assertEqual(r["status"],"retrieved")
        self.assertIn("28/132",r["answer"])
        self.assertIn("data/payment_attempts.csv",r["source"])
    def test_unrelated_question(self):
        r=self.assistant.ask("Tell me how to bake a chocolate cake")
        self.assertEqual(r["status"],"no_match")
        self.assertIsNone(r["source"])
    def test_invalid_input(self):
        for x in [""," ",None,"x"*501]:
            with self.subTest(x=x): 
                with self.assertRaises(ValueError):self.assistant.ask(x)
    def test_unique_evidence_ids(self):
        records=build_evidence(self.rows)
        self.assertEqual(len(records),len({e.id for e in records}))
if __name__=="__main__":unittest.main()
