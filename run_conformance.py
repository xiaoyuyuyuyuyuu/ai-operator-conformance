import argparse
import json
import math
import platform
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx.reference import ReferenceEvaluator
from attention_semantics import attention, scalar_oracle
from onnx_models import make_decomposed, make_native_post


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="results")
    opts=ap.parse_args()
    dest=Path(opts.out)
    dest.mkdir(parents=True,exist_ok=True)
    so=ort.SessionOptions()
    so.intra_op_num_threads=1
    so.inter_op_num_threads=1
    # Disable runtime graph optimizations to validate the portable decomposition.
    so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    r=np.random.default_rng(20261226)
    cases=[]
    cases.append(("counterexample",
        np.array([[[[1.]]]],np.float32),np.array([[[[-4.],[0.],[4.]]]],np.float32),
        np.array([[[[0.],[1.],[999.]]]],np.float32),np.array([4.,2.,-4.],np.float32),
        np.array([True,True,False]),1.,1.))
    for seed in range(12):
        q=r.normal(size=(2,4,3,7)).astype(np.float32)
        k=r.normal(size=(2,2,5,7)).astype(np.float32)
        v=r.normal(size=(2,2,5,6)).astype(np.float32)
        bias=r.normal(size=(1,4,1,5)).astype(np.float32)
        mask=r.random((2,1,3,5))>.35
        mask[0,0,1,:]=False
        cases.append((f"gqa_{seed:02}",q,k,v,bias,mask,[0.,.5,3.][seed%3],1/math.sqrt(7)))
    rows=[]
    native=[]
    for name,q,k,v,bias,mask,cap,scale in cases:
        for order in ("pre","post"):
            exp,p=scalar_oracle(q,k,v,bias=bias,mask=mask,softcap=cap,scale=scale,order=order)
            model=make_decomposed(q.shape,k.shape,v.shape,bias.shape,mask.shape,cap,scale,order)
            feeds=dict(Q=q,K=k,V=v,bias=bias,mask=mask)
            y,z=ReferenceEvaluator(model).run(None,feeds)
            ort_y,ort_p=ort.InferenceSession(model.SerializeToString(),so,providers=["CPUExecutionProvider"]).run(None,feeds)
            for backend,yy,zz in (("onnx-reference",y,z),("onnxruntime-cpu",ort_y,ort_p)):
                np.testing.assert_allclose(yy,exp,atol=3e-6,rtol=3e-6)
                np.testing.assert_allclose(zz,p,atol=3e-6,rtol=3e-6)
                np.testing.assert_array_equal(zz[~np.broadcast_to(mask,zz.shape)],0.)
                rows.append(dict(case=name,order=order,backend=backend,max_output_abs_error=float(np.max(np.abs(yy-exp))),max_probability_abs_error=float(np.max(np.abs(zz-p)))))
            if name=="counterexample":
                onnx.save(model,dest/f"{order}_bias.onnx")
        post,_=attention(q,k,v,bias=bias,mask=mask,softcap=cap,scale=scale,order="post")
        pre,_=attention(q,k,v,bias=bias,mask=mask,softcap=cap,scale=scale,order="pre")
        model=make_native_post(q.shape,k.shape,v.shape,cap,scale)
        numeric_mask=np.where(np.broadcast_to(mask,(q.shape[0],q.shape[1],q.shape[2],k.shape[2])),np.broadcast_to(bias,(q.shape[0],q.shape[1],q.shape[2],k.shape[2])),-np.inf).astype(np.float32)
        feeds=dict(Q=q,K=k,V=v,attn_mask=numeric_mask)
        y=ReferenceEvaluator(model).run(None,feeds)[0]
        np.testing.assert_allclose(y,post,atol=3e-6,rtol=3e-6)
        # Native ORT is separately classified. Unsupported kernels are NOT passes.
        entry=dict(case=name,reference_post_abs_error=float(np.max(np.abs(y-post))),pre_vs_post_abs_diff=float(np.max(np.abs(pre-post))))
        try:
            oy=ort.InferenceSession(model.SerializeToString(),so,providers=["CPUExecutionProvider"]).run(None,feeds)[0]
            entry["ort_native_abs_error"]=float(np.max(np.abs(oy-post))) if np.isfinite(oy).all() else None
            entry["ort_native_status"]="pass" if np.allclose(oy,post,rtol=3e-6,atol=3e-6) else "numerical_mismatch"
        except Exception as e:
            entry.update(ort_native_status="unsupported_or_error",reason=str(e)[:500])
        native.append(entry)
        if name=="counterexample":
            onnx.save(model,dest/"native_post_bias.onnx")
            np.savez(dest/"counterexample.npz",Q=q,K=k,V=v,bias=bias,mask=mask,native_attn_mask=numeric_mask,expected_pre=pre,expected_post=post)
    schema=onnx.defs.get_schema("Attention")
    env=dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,onnx=onnx.__version__,onnxruntime=ort.__version__,providers=ort.get_available_providers(),attention_schema_version=schema.since_version,attention_inputs=[x.name for x in schema.inputs])
    report=dict(environment=env,cases=len(cases),graph_checks=len(rows),graph_max_abs_output_error=max(r["max_output_abs_error"] for r in rows),graph_max_abs_probability_error=max(r["max_probability_abs_error"] for r in rows),counterexample_pre=float(np.load(dest/"counterexample.npz")["expected_pre"].item()),counterexample_post=float(np.load(dest/"counterexample.npz")["expected_post"].item()),graph_results=rows,native_results=native)
    (dest/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    summary={k:v for k,v in report.items() if k not in ("graph_results","native_results")}
    summary["native_ort_status_counts"]={s:sum(x["ort_native_status"]==s for x in native) for s in sorted(set(x["ort_native_status"] for x in native))}
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
