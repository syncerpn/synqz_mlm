from quantizer.MALog import MALog

_quantizers = {
    "malog": MALog,
}

def load_config(config_file):
    raw_data = []
    with open(config_file, "r") as f:
        raw_data = f.readlines()

    data = [d.strip().split() for d in raw_data]
    return data

def config(core, args):
    core_params = dict(core.named_parameters())

    core_quantizers = {}
    config = load_config(args.quantizer)
    for name, scheme, *quantizer_args in config:
        assert name in core_params, f"[erro] {name} not existed in model"
        assert scheme in _quantizers, f"[erro] unknown scheme {scheme}"
        print(f"[info] hook quantizer: {name}")
        core_quantizers[name] = _quantizers[scheme](core_params[name], name, quantizer_args)

    return core_quantizers

print("[ ok ] Module 'quantizer'")