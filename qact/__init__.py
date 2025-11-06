from qact.AUniform import AUniform
from qact.AUniformP import AUniformP
from qact.AUniformFloat import AUniformFloat
from qact.AUniformPFloat import AUniformPFloat
from qact.AMALogMul import AMALogMul
from qact.AMALogMulP import AMALogMulP

_qacts = {
	"auniform": AUniform,
    "auniformp": AUniformP,
    "auniformfloat": AUniformFloat,
    "auniformpfloat": AUniformPFloat,
    "amalogmul": AMALogMul,
    "amalogmulp": AMALogMulP,
}

def load_config(config_file):
    raw_data = []
    with open(config_file, "r") as f:
        raw_data = f.readlines()

    data = [d.strip().split() for d in raw_data]
    return data

def config(core, args):
    core_modules = dict(core.named_modules())

    core_qacts = {}
    config = load_config(args.qact)
    for name, scheme, *qact_args in config:
        assert name in core_modules, f"[erro] {name} not existed in model"
        assert scheme in _qacts, f"[erro] unknown scheme {scheme}"
        print(f"[info] hook activation quantization: {name}")
        core_qacts[name] = _qacts[scheme](core_modules[name], name, qact_args)

    return core_qacts

print("[ ok ] Module 'qact'")