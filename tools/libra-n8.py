# O Libra-TTS do King: a conversao ONNX do Freegma (talker e decoder com pesos fp16 + Cast, predictor int8 dinamico) com
# o talker em pesos de 8 bits por blocos de 32 (MatMulNBits, conta em int8: accuracy_level 4). Na CPU (Ryzen 7 5700X3D)
# o talker cai de ~31 para ~20 ms por quadro de 80 ms e a fala continua igual (o Parakeet transcreve o mesmo texto); o int8
# dinamico comum (por tensor ou por canal) estraga a fala.
#
# uso: python tools/libra-n8.py SRC DST
#   SRC: tokenizer.json, config.json (o libra-config.json do Freegma) e onnx/{talker,predictor,decoder}.onnx
#        (bucket do Freegma, prod/voices/libra-a29b9e6-w16/)
#   DST: a pasta para o --tts do king-server
# precisa de onnx, onnxruntime (>= 1.20) e onnx_ir.
import os, shutil, sys, tempfile
import numpy as np, onnx
from onnx import numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer

src, dst = sys.argv[1:3]
os.makedirs(f"{dst}/onnx", exist_ok=True)
for f in ("tokenizer.json", "config.json", "onnx/predictor.onnx", "onnx/decoder.onnx"):
    shutil.copyfile(f"{src}/{f}", f"{dst}/{f}")

# os pesos fp16 voltam a fp32 sem o Cast (o quantizador so ve MatMul com peso constante)
m = onnx.load(f"{src}/onnx/talker.onnx")
g = m.graph
casts = [n for n in g.node if n.op_type == "Cast" and n.input[0].endswith("__f16")]
inits = {t.name: t for t in g.initializer}
for n in casts:
    t = inits.pop(n.input[0])
    g.initializer.remove(t)
    g.initializer.append(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), n.output[0]))
    g.node.remove(n)
with tempfile.TemporaryDirectory() as tmp:
    onnx.save(m, f"{tmp}/talker32.onnx", save_as_external_data=True, all_tensors_to_one_file=True, location="talker32.data")
    del m, g, inits
    cfg = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, accuracy_level=4, bits=8)
    q = MatMulNBitsQuantizer(onnx.load(f"{tmp}/talker32.onnx"), algo_config=cfg)
    q.process()
    q.model.save_model_to_file(f"{dst}/onnx/talker.onnx", False)
print(f"{dst}/onnx/talker.onnx: {os.path.getsize(f'{dst}/onnx/talker.onnx')} bytes")
