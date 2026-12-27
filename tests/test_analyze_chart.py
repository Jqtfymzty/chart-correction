"""仅使用内存模拟的计分样例。不读取实验结果，不产生模拟结果文件。"""
import hashlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import analyze_chart as a


def synthetic(n=3):
    gold, requests, sources = {}, {}, []
    preds = {name: {} for name in a.NAMES}
    for domain in a.DOMAINS:
        for b in range(n):
            mirror = f"{domain}_{b:03d}"
            for j in range(2):
                g = f"{mirror}_{j}"
                sources.append(dict(group=g, data={"A": 20, "B": 30}, image=g, query=["A", "B"],
                                    domain=domain, mirror=mirror))
                for c, x, edited in zip(a.CONDITIONS, [20, 40, 25, 20], ["none", "X", "X", "other"]):
                    rid = g + c
                    truth = dict(x=x, y=30, larger="X" if x > 30 else "Y")
                    gold[rid] = dict(id=rid, group=g, condition=c, edited=edited, **truth)
                    requests[rid] = dict(id=rid, prompt="test", image=g)
                    for name in a.NAMES:
                        preds[name][rid] = dict(id=rid, raw=json.dumps(truth), method=name)
    return gold, requests, sources, preds


def pick(rows, method, metric="joint_accuracy", domain="all", condition="all"):
    return next(r for r in rows if (r["method"], r["domain"], r["condition"], r["metric"]) ==
                (method, domain, condition, metric))


class TestChartStats(unittest.TestCase):
    def test_paired_stratified_ci(self):
        gold, req, src, preds = synthetic()
        for rid, row in gold.items():
            if rid.startswith("ood") and row["condition"] == "flip":
                preds["sft_42"][rid]["raw"] = "invalid"
                preds["larger_42"][rid]["raw"] = "invalid"
            if rid.startswith("id") and row["condition"] == "preserve":
                preds["xy_123"][rid]["raw"] = json.dumps(dict(x=25, y=30, larger="X"))
                preds["larger_123"][rid]["raw"] = preds["xy_123"][rid]["raw"]
        matrix = a.cube(gold, preds, a.blocks(gold, src, expected=3))
        rows = a.estimate(matrix, 1200)
        sft = pick(rows,"sft")
        self.assertEqual(sft["denominator_per_seed"],48)
        self.assertAlmostEqual(sft["mean"],1-1/24)
        self.assertAlmostEqual(pick(rows,"sft","group_accuracy")["mean"],1-1/6)
        self.assertAlmostEqual(pick(rows,"sft","edited_accuracy")["mean"],1-1/12)
        self.assertAlmostEqual(pick(rows,"sft","unchanged_accuracy")["mean"],1-1/24)
        self.assertAlmostEqual(pick(rows,"xy","numbers_accuracy")["mean"],1)
        self.assertEqual(pick(rows,"frozen")["seed_sample_sd"],None)
        diff = pick(rows,"xy_minus_sft")
        self.assertAlmostEqual(diff["seed_42"],1/8)
        self.assertAlmostEqual(diff["seed_123"],-1/8)
        self.assertAlmostEqual(diff["seed_sample_sd"],1/8)
        self.assertAlmostEqual(diff["ci_low"],0)
        self.assertAlmostEqual(diff["ci_high"],0)
        self.assertAlmostEqual(pick(rows,"xy_minus_larger")["mean"],1/24)
        self.assertAlmostEqual(pick(rows,"xy_minus_sft",domain="ood",condition="flip")["ci_low"],1/3)
        cases = a.examples(gold, req, src, preds)
        self.assertEqual({e["outcome"] for e in cases},{"退步","修复"})

    def test_block_resampling_reproducible(self):
        gold, _, src, preds = synthetic(2)
        for name in a.NAMES:
            for rid in gold:
                if rid.startswith("id_000") and name not in a.FAMILIES["xy"]:
                    preds[name][rid]["raw"] = "wrong"
        matrix = a.cube(gold,preds,a.blocks(gold,src,expected=2))
        rows = a.estimate(matrix, 1100)
        self.assertEqual(rows,a.estimate(matrix,1100))
        diff = pick(rows,"xy_minus_sft")
        self.assertEqual((diff["mean"],diff["ci_low"],diff["ci_high"]),(.25,0,.5))
        self.assertEqual(pick(rows,"xy_minus_sft",domain="ood")["mean"],0)
        self.assertEqual(pick(rows,"xy_minus_sft",domain="id")["ci_high"],1)
        self.assertEqual(pick(rows,"xy_minus_larger")["seed_sample_sd"],0)

    def test_checks(self):
        gold, _, src, preds = synthetic()
        with self.assertRaises(ValueError):
            a.blocks(gold,src[:-1],expected=3)
        src[0]["domain"]="ood"
        with self.assertRaises(ValueError):
            a.blocks(gold,src,expected=3)
        with self.assertRaises(ValueError):
            a.verify_plan(dict(seeds=a.SEEDS, modes=a.MODES, max_steps=1, epochs=2, js_weight=1))
        rows = list(preds["frozen"].values())
        for r in rows:
            r["fingerprint"]="ok"
        for bad in (rows[:-1],rows[::-1],rows+[rows[0]]):
            with self.assertRaises(ValueError):
                a.check_predictions(bad, list(gold), "frozen", "ok")
        with self.assertRaises(ValueError):
            a.check_predictions(rows, list(gold), "frozen", "bad")

    def test_export(self):
        gold, req, src, preds = synthetic()
        next(iter(preds["xy_123"].values()))["raw"]="invalid"
        rows = a.estimate(a.cube(gold,preds,a.blocks(gold,src,expected=3)),1000)
        cases = a.examples(gold,req,src,preds)
        fs = {}
        class Writer(io.StringIO):
            def __init__(self,path):
                super().__init__()
                self.path = path
            def close(self):
                if not self.closed:
                    fs[self.path.name]=self.getvalue()
                super().close()
        def writer(path,mode,*args,**kwargs):
            self.assertEqual(mode,"w")
            return Writer(path)
        with patch.object(Path,"mkdir"),patch.object(Path,"open",writer):
            a.save(Path("mock"),rows,cases,{"mock":True})
        self.assertEqual(json.loads(fs["analysis.json"])["results"],rows)
        self.assertEqual(len(fs["metrics.csv"].splitlines()),1+len(rows))
        self.assertIn("退步",fs["cases.txt"])

    def test_full_in_memory_load(self):
        # 所有路径都由内存字典处理。测试对应驱动的真实文件结构和指纹。
        gold, req, src, preds = synthetic(50)
        fs = {}
        def put(path,obj,lines=False):
            raw = "".join(json.dumps(v)+"\n" for v in obj) if lines else json.dumps(obj)
            fs[Path(path)] = raw.encode()
            return hashlib.sha256(fs[Path(path)]).hexdigest()
        def reader(path,mode="r",*args,**kwargs):
            return io.BytesIO(fs[path]) if "b" in mode else io.StringIO(fs[path].decode())
        top = {f"test/{k}.jsonl":put(f"D/test/{k}.jsonl",v,True)
               for k,v in [("sources",src),("requests",req.values()),("answers",gold.values())]}
        top["train/pairs.jsonl"]="pairs"
        dataset = put("D/sha256.json",top)
        code = put(a.score.__file__, "mock")
        bh = put("R/base.json",dict(code={"score.py":code}))
        ph = put("R/plan.json",dict(seeds=a.SEEDS,modes=a.MODES,epochs=2,max_steps=None,js_weight=1,data=dataset))
        test, sigs, dev = {}, {}, {}
        for name in a.NAMES:
            dev[name] = put(f"R/dev/{name}.metrics.json",{})
            if name in a.BASE:
                sigs[name]=None
            else:
                mode, seed = name.split("_")
                root = Path("R/train")/name
                put(root/"config.json",dict(mode=mode,seed=int(seed),pairs_sha256="pairs",pairs=1008))
                summary = dict(mode=mode,seed=int(seed),pairs_seen=2016)
                sigs[name] = [put(root/"summary.json",summary), put(root/"adapter/adapter_model.safetensors","mock"),
                              put(root/"adapter/adapter_config.json","config")]
            fp = hashlib.sha256(json.dumps([name,bh,top["test/requests.jsonl"],sigs[name]]).encode()).hexdigest()
            for r in preds[name].values():
                r["fingerprint"]=fp
            put("R/test/"+name+".jsonl",preds[name].values(),True)
            test[name] = put("R/test/"+name+".metrics.json",a.score.evaluate(gold.values(),preds[name].values()))
        put("R/dev_complete.json",dict(plan=ph,models=sigs,dev=dev))
        put("R/complete.json",test)
        with patch.object(Path,"open",reader), patch.object(Path,"exists",return_value=False):
            g, _, ss, pp, provenance = a.load(Path("R"),Path("D"))
            self.assertEqual(len(g),800)
            self.assertFalse(provenance["adapter_files_verified"])
            self.assertEqual(len(a.blocks(g,ss)["ood"]),50)
            self.assertEqual(len(pp),11)
            with patch.object(Path,"exists",return_value=True):
                self.assertTrue(a.load(Path("R"),Path("D"))[-1]["adapter_files_verified"])
                put("R/train/sft_42/adapter/adapter_model.safetensors","modified")
                with self.assertRaisesRegex(ValueError,"适配器签名错误"):
                    a.load(Path("R"),Path("D"))
            next(iter(preds["frozen"].values()))["raw"]="tampered"
            put("R/test/frozen.jsonl",preds["frozen"].values(),True)
            with self.assertRaisesRegex(ValueError,"复算不一致"):
                a.load(Path("R"),Path("D"))


if __name__ == "__main__":
    unittest.main()
