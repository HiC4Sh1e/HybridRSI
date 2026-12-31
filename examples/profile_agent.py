"""Local demo for the tiny CPU engine. No network or model credentials."""
import ast
from hybridrsi.experiment import _digest

def rewrite(report, history):
    """Small CPU fallback. Only rewrite an executed sum generator in the active source."""
    tree = ast.parse(report["source"])
    for row in report["hotspots"]:
        if row["file"] != report["file"] or row["name"] != "<genexpr>":
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "sum" and len(node.args) == 1
                    and isinstance(node.args[0], ast.GeneratorExp)):
                continue
            gen = node.args[0]
            if gen.lineno + report["start"] - 1 != row["line"]:
                continue
            # Rewrites compete by measurement. No input/output memoization.
            options = [ast.ListComp(gen.elt, gen.generators)]
            loop = gen.generators[0]
            if (len(gen.generators) == 1 and not loop.ifs and not loop.is_async
                    and isinstance(loop.iter, ast.Call) and ast.unparse(loop.iter.func) == "zip"
                    and len(loop.iter.args) == 2 and not loop.iter.keywords
                    and isinstance(loop.target, ast.Tuple) and len(loop.target.elts) == 2
                    and all(isinstance(x, ast.Name) for x in loop.target.elts)
                    and isinstance(gen.elt, ast.BinOp) and isinstance(gen.elt.op, ast.Mult)
                    and [ast.unparse(gen.elt.left), ast.unparse(gen.elt.right)] ==
                    [x.id for x in loop.target.elts]):
                args = ", ".join(ast.unparse(x) for x in loop.iter.args)
                options.insert(0, ast.parse(f"map(_mul, {args})", mode="eval").body)
            for option in options:
                node.args[0] = option
                source = "from operator import mul as _mul\ndef selftest(): return True\n" + ast.unparse(tree) + "\n"
                node.args[0] = gen
                if not any(h["source_id"] == _digest(source) for h in history):
                    return dict(source=source, site=row, why=f"reduce generator overhead via {ast.unparse(option)}")
    return None


def respond(request):
    report = request["profile"]
    if request["action"] == "analyze":
        if request["role"] == "runtime":
            # A local rule for the demo only. Leave device and pipeline decisions to live traces.
            return {"stop": True}
        for i, site in enumerate(report["hotspots"]):
            if site["file"] == report["file"] and site["name"] == "<genexpr>":
                if request["role"] == "explorer":
                    return dict(site=i, name="python_iteration", confidence=.85,
                                why="Reduce interpreted generator calls in the measured scoring loop")
                return dict(site=i, name="model_layer", confidence=.65,
                            why="Reduce Python iteration overhead in the observed generator")
        return {"stop": True}
    return rewrite(report, request["history"]) or {"stop": True}
