"""Private end-state measurements. No return channel to the model or motor commands."""

from cueshift.core.challenges import separation


def miss_mm(task, family):
    judge, env = task.c.judge, task.c.e
    p = judge.pos()
    if family == "route":
        return max(1000 * separation(p[i], env.dest[i]) for i in (0, 1))
    if family == "feedback":
        return 1000 * separation(p[0], env.pads[0])
    if family == "dispatch":
        return 1000 * separation(p[judge.target], env.pads[env.order.dock])
    assert family == "sense"
    return 1000 * separation(p[0], env.pads[env.light])
