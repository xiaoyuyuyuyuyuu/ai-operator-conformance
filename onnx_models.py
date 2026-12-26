"""Standard ONNX graph reference and native post-cap comparison.

There is no custom ONNX op or modified runtime; the experimental order
is expressed solely with existing opset-24 operators.
"""
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper


def _make(nodes, inputs, outputs, initializers=()):
    g=h.make_graph(nodes,"attention_bias_experiment",inputs,outputs,list(initializers))
    m=h.make_model(g,opset_imports=[h.make_opsetid("",24)],ir_version=10)
    onnx.checker.check_model(m)
    return m


def make_decomposed(q_shape,k_shape,v_shape,bias_shape,mask_shape,cap,scale,order="pre"):
    b,hq,s,d=q_shape
    _,hk,t,_=k_shape
    dv=v_shape[-1]
    if hq%hk or order not in ("pre","post"):
        raise ValueError("invalid GQA ratio/order")
    n=[]
    init=[]
    def const(name,value,dtype=np.float32):
        init.append(numpy_helper.from_array(np.asarray(value,dtype=dtype),name))
    def op(kind,ins,out,**attrs):
        n.append(h.make_node(kind,ins,[out],**attrs))
        return out
    const("heads",np.arange(hq)//(hq//hk),np.int64)
    const("scale",scale)
    const("zero",0.)
    const("minus_inf",-np.inf)
    const("axes",[-1],np.int64)
    const("score_shape",[b,hq,s,t],np.int64)
    kk=op("Gather",["K","heads"],"K_h",axis=1)
    vv=op("Gather",["V","heads"],"V_h",axis=1)
    kt=op("Transpose",[kk],"Kt",perm=[0,1,3,2])
    score=op("Mul",[op("MatMul",["Q",kt],"raw"),"scale"],"scaled")
    if order=="pre":
        score=op("Add",[score,"bias"],"biased")
    if cap>0:
        const("cap",cap)
        score=op("Mul",[op("Tanh",[op("Div",[score,"cap"],"div")],"tanh"),"cap"],"capped")
    if order=="post":
        score=op("Add",[score,"bias"],"biased")
    allowed=op("Expand",["mask","score_shape"],"allowed")
    masked=op("Where",[allowed,score,"minus_inf"],"masked")
    count=op("ReduceSum",[op("Cast",[allowed],"mask_float",to=T.FLOAT),"axes"],"count",keepdims=1)
    active=op("Greater",[count,"zero"],"active")
    safe=op("Where",[active,masked,"zero"],"safe")
    p=op("Softmax",[safe],"probs_raw",axis=-1)
    p=op("Where",[allowed,p,"zero"],"P")
    op("MatMul",[p,vv],"Y")
    inp=[h.make_tensor_value_info(x,T.FLOAT,list(sh)) for x,sh in (("Q",q_shape),("K",k_shape),("V",v_shape),("bias",bias_shape))]
    inp.append(h.make_tensor_value_info("mask",T.BOOL,list(mask_shape)))
    out=[h.make_tensor_value_info("Y",T.FLOAT,[b,hq,s,dv]),h.make_tensor_value_info("P",T.FLOAT,[b,hq,s,t])]
    return _make(n,inp,out,init)


def make_native_post(q_shape,k_shape,v_shape,cap,scale):
    b,hq,s,d=q_shape
    t=k_shape[2]
    shapes=(("Q",q_shape),("K",k_shape),("V",v_shape),("attn_mask",(b,hq,s,t)))
    inp=[h.make_tensor_value_info(x,T.FLOAT,list(sh)) for x,sh in shapes]
    out=[h.make_tensor_value_info("Y",T.FLOAT,[b,hq,s,v_shape[-1]])]
    node=h.make_node("Attention",["Q","K","V","attn_mask"],["Y"],softcap=float(cap),scale=float(scale))
    return _make([node],inp,out)
