"""Review a policy before loading it. It executes in the model process."""


def selftest():
    return True


def infer(engine, request):
    if request.get("max_new_tokens", 1) < 1:
        raise ValueError("positive token budget required")
    return engine.infer(request)
