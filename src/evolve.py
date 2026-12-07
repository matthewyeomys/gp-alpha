import operator
import random
import numpy as np
import pandas as pd
from functools import partial
from deap import base, creator, gp, tools, algorithms

from src import operators as ops
from src.fitness import fitness, neutralize, BAD_SCORE
from src.backtest import long_short_weights, backtest, summarize

BASIC_INPUTS = ["open", "high", "low", "close", "volume", "returns"]
EXTENDED_INPUTS = BASIC_INPUTS + ["overnight", "intraday", "dollar_volume"]
INPUTS = BASIC_INPUTS
WINDOWS = [5, 10, 20]

def inputs_for(kind: str = "basic") -> list[str]:
    return EXTENDED_INPUTS if kind == "extended" else BASIC_INPUTS

def build_pset(kind: str = "basic"):
    names = inputs_for(kind)
    pset = gp.PrimitiveSet("MAIN", len(names))
    pset.renameArguments(**{f"ARG{i}": name for i, name in enumerate(names)})

    for f in [ops.add, ops.sub, ops.mul, ops.div]:
        pset.addPrimitive(f, 2, name = f.__name__)

    pset.addPrimitive(ops.rank, 1, name= "rank")
    for d in WINDOWS:
        for f in [ops.delta, ops.delay, ops.ts_mean, ops.ts_std]:
            pset.addPrimitive(partial(f, d = d), 1, name = f"{f.__name__}_{d}")

    if kind == "extended":
        for d in WINDOWS:
            for f in [ops.ts_max, ops.ts_min, ops.ts_rank]:
                pset.addPrimitive(partial(f, d=d), 1, name = f"{f.__name__}_{d}")
        for d in [10, 20]:
            pset.addPrimitive(partial(ops.ts_corr, d=d), 2, name = f"ts_corr_{d}")
        for f, name in [(ops.abs_, "abs"), (ops.sign, "sign"),
                        (ops.log_, "log"), (ops.zscore, "zscore")]:
            pset.addPrimitive(f, 1, name=name)

    return pset

def make_toolbox(pset, train_inputs, train_fwd, cfg, train_ref=None):
    """DEAP toolbox. If train_ref is given, fitness scores only the part of each
    signal that is NOT explained by train_ref (orthogonal alpha search)."""
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights = (1.0,))
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset = pset, min_=1, max_=3)
    tb.register("individual", tools.initIterate, creator.Individual, tb.expr)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("compile", gp.compile, pset = pset)

    g = cfg["gp"]
    lam_turnover = g.get("turnover_penalty", 0.0)       # IC points per unit of daily turnover
    lam_size = g["complexity_penalty"]                  # IC points per node
    quantile = cfg["backtest"]["quantile"]

    cache = {}
    def evaluate(ind):
        key = str(ind)
        if key not in cache:
            turnover = np.nan
            try:
                func = tb.compile(expr=ind)
                with np.errstate(all="ignore"):
                    signal = func(*train_inputs)
                scored = signal if train_ref is None else neutralize(signal, train_ref)
                ic = fitness(scored, train_fwd)
                if ic != BAD_SCORE and lam_turnover > 0:
                    w = long_short_weights(signal.replace([np.inf, -np.inf], np.nan), quantile)
                    turnover = w.diff().abs().sum(axis=1).mean()
            except Exception:
                ic = BAD_SCORE
            if not np.isfinite(ic):
                ic = BAD_SCORE
            score = ic - lam_size * len(ind)
            if ic != BAD_SCORE and lam_turnover > 0:
                score -= lam_turnover * (turnover if np.isfinite(turnover) else 2.0)
            cache[key] = (ic, turnover, score)

        ic, turnover, score = cache[key]
        ind.raw_ic = ic                              # raw IC, for reporting only
        ind.turnover = turnover                      # train turnover (NaN if not measured)
        return (score,)                              # objective used for selection

    tb.register("evaluate", evaluate)

    tb.register("select", tools.selTournament, tournsize=cfg["gp"]["tournament_size"])
    tb.register("mate", gp.cxOnePoint)
    tb.register("expr_mut", gp.genFull, min_=0, max_=2)
    tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=pset)

    limit = gp.staticLimit(key=operator.attrgetter("height"), max_value=cfg["gp"]["max_depth"])
    tb.decorate("mate", limit)
    tb.decorate("mutate", limit)
    return tb


def run(tb, cfg):
    g = cfg["gp"]
    random.seed(g["seed"]); np.random.seed(g["seed"])
    pop = tb.population(n=g["population"])
    hof = tools.HallOfFame(10)                          # best 10 formulas ever seen
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("max", np.max); stats.register("avg", np.mean)

    pop, log = algorithms.eaSimple(pop, tb, cxpb=g["crossover_prob"], mutpb=g["mutation_prob"],
                                ngen=g["generations"], stats=stats, halloffame=hof, verbose=True)
    return pop, log, hof


def score_on(tb, ind, inputs, fwd, ref=None):
    """IC of one formula on any period (used for validation, never for selection).
    With ref, scores only the part of the signal not explained by ref."""
    try:
        with np.errstate(all="ignore"):
            sig = tb.compile(expr=ind)(*inputs)
            s = fitness(sig if ref is None else neutralize(sig, ref), fwd)
    except Exception:
        s = BAD_SCORE
    return s if np.isfinite(s) else BAD_SCORE


def trade_on(tb, ind, inputs, fwd1, cfg):
    """Backtest one formula on any period: (avg daily turnover, net Sharpe). Reporting only."""
    try:
        with np.errstate(all="ignore"):
            sig = tb.compile(expr=ind)(*inputs).replace([np.inf, -np.inf], np.nan)
        bt = backtest(sig, fwd1, cfg["backtest"]["quantile"], cfg["backtest"]["cost_bps"])
        sm = summarize(bt)
        return sm["avg_daily_turnover"], sm["net_sharpe"]
    except Exception:
        return np.nan, np.nan


def run_tracked(tb, cfg, val_inputs, val_fwd, verbose=True, val_fwd1=None, val_ref=None):
    """Evolve, recording the best formula's train and validation scores every generation.

    val_fwd:  validation target (the forward returns IC is measured on)
    val_fwd1: optional 1-day validation forward returns; if given, also records the
              best formula's validation turnover and net Sharpe after costs.
    val_ref:  optional validation reference signal. If given, "val" is the orthogonal
              IC (beyond val_ref) and "val_raw" the ordinary IC.
    """
    g = cfg["gp"]
    random.seed(g["seed"]); np.random.seed(g["seed"])

    pop = tb.population(n=g["population"])
    for ind in pop:
        ind.fitness.values = tb.evaluate(ind)
    hof = tools.HallOfFame(10)
    records = []
    val_cache = {}

    for gen in range(g["generations"] + 1):
        if gen > 0:
            # one generation of evolution (what eaSimple does internally)
            offspring = tb.select(pop, len(pop))
            offspring = algorithms.varAnd(offspring, tb, g["crossover_prob"], g["mutation_prob"])
            for ind in offspring:
                if not ind.fitness.valid:            # only new or changed formulas
                    ind.fitness.values = tb.evaluate(ind)
            pop = offspring

        hof.update(pop)
        best = hof[0]                                # best formula found so far

        key = str(best)
        if key not in val_cache:                     # best often unchanged for many generations
            v_ic = score_on(tb, best, val_inputs, val_fwd, ref=val_ref)
            v_raw = score_on(tb, best, val_inputs, val_fwd) if val_ref is not None else v_ic
            v_to, v_sh = trade_on(tb, best, val_inputs, val_fwd1, cfg) if val_fwd1 is not None else (np.nan, np.nan)
            val_cache[key] = (v_ic, v_raw, v_to, v_sh)
        v_ic, v_raw, v_to, v_sh = val_cache[key]

        records.append({
            "gen": gen,
            "train": best.raw_ic,                    # IC used in fitness (orthogonal if train_ref given)
            "train_penalised": best.fitness.values[0],
            "train_turnover": best.turnover,
            "val": v_ic,
            "val_raw": v_raw,
            "val_turnover": v_to,
            "val_net_sharpe": v_sh,
            "size": len(best),
            "formula": key,
        })
        if verbose:
            print(gen, round(best.raw_ic, 4), round(v_ic, 4))

    return pop, hof, pd.DataFrame(records)
