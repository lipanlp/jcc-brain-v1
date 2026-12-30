"""AI display provenance, separate from shop permission and sample counters."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json

from jccbrain.core.buy_source import buy_dependencies, buy_fingerprint
from jccbrain.core.models import GameState, Phase
from jccbrain.engine.economy import hp_rank
from jccbrain.engine.stabilizer import CARRY


@dataclass(frozen=True)
class AiSource:
    session: int
    revision: int = 0             # monotonic semantic generation, including A -> B -> A
    sequence: int = 0             # publication order, not a capture/read timestamp
    generation: int = 0
    selection: str = ''
    season: str = ''
    input_epoch: int = 0
    stage: str | None = None
    phase: str = 'unknown'
    fingerprint: str = ''
    ready: bool = False


@dataclass(frozen=True)
class AiProjection:
    source: AiSource
    valid: bool = False
    text: str = ''
    augment: str | None = None
    options: tuple[str, ...] = ()
    buy_frame: int = 0  # actual request provenance, not relabelled on ordinary reads


def ai_order(source):
    if isinstance(source, dict):
        return tuple(source[k] for k in ('session', 'revision', 'sequence'))
    return source.session, source.revision, source.sequence


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def raw_semantics(state, *, observed=False):
    return digest(_semantic_parts(state, observed=observed))


def semantic_diff(state, other, *, observed=False, other_observed=False):
    """Names of the AI semantic parts (and buy fields) that differ; diagnostics only."""
    a, b = _semantic_parts(state, observed=observed), _semantic_parts(other, observed=other_observed)
    names = ['stage', 'phase', 'buy', 'augments', 'augments_taken', 'item_bench', 'units']
    out = [n for n, x, y in zip(names, a, b) if n != 'buy' and x != y]
    if a[2] != b[2]:
        da = buy_dependencies(_without_shop(state), observed=observed)
        db = buy_dependencies(_without_shop(other), observed=other_observed)
        out += ['buy.' + k for k in sorted(set(da) | set(db)) if da.get(k) != db.get(k)]
    return out


def _without_shop(state):
    # In nonpurchase scenes the stabilizer intentionally carries the last shop
    # as stale history. It is not a currently visible shop or an AI buy permit.
    if state.phase in (Phase.AUGMENT, Phase.CAROUSEL):
        return replace(state, shop_open=False, shop=[None] * 5, raw={**state.raw, 'shop': {'stale': False}})
    return state


def _semantic_parts(state, *, observed=False):
    # buy_fingerprint already normalizes raw/derived hp_rank and ignores timer,
    # coordinates and sample IDs. Add LLM inventory and actual option content.
    return [state.stage, state.phase.value, buy_fingerprint(_without_shop(state), observed=observed),
            [(a.name, a.desc[:80]) for a in state.augments], state.augments_taken,
            semantic_value(state.item_bench), [(u.name, u.star, u.known, semantic_value(u.items)) for u in state.units]]


def observed_view(state, raw):
    """Stabilized state limited to what this raw frame actually shows.

    The stabilizer carries values the current scene hides (gold/level while
    the shop bar is gone on the augment screen, a briefly covered board...).
    Those carried values are fine for the prompt, but comparing them with the
    raw frame would never confirm the AI source in such scenes.
    """
    seen, out = raw.raw or {}, dict(state.raw or {})
    if not out:
        return state
    for k in CARRY:
        if seen.get(k) is None:
            out[k] = None
    if hp_rank(raw) is None:
        out['hp_rank'] = None  # 自己血量被遮时名次只是沿用，当前画面推不出
    if not (seen.get('shop') or {}).get('open'):
        out['shop'] = seen.get('shop')
    # 海克斯/选秀界面棋盘变暗，星级、名字常读不出；稳定器按位置补上的值也不算本帧所见。
    for zone in ('board', 'bench', 'traits'):
        out[zone] = seen.get(zone)
    if not seen.get('augments') or not all(a.get('name') for a in seen['augments']):
        out['augments'] = seen.get('augments')
    out['augments_taken'] = seen.get('augments_taken')
    return GameState.from_dict(out)


def ai_scene(state):
    return (bool(state.stage) and state.phase in (Phase.PLANNING, Phase.COMBAT, Phase.AUGMENT, Phase.CAROUSEL)
            and not state.units_stale and not (state.viewing and state.viewing.get('self') is False))


def semantic_value(value):
    """Ignore item/unit sampling coordinates, never change the prompt itself."""
    if isinstance(value, list):
        return [semantic_value(v) for v in value]
    if isinstance(value, dict):
        ignored = {'x', 'y', 'bbox', 'rect', 'frame_id', 'timestamp'} if 'name' in value else set()
        return {k: semantic_value(v) for k, v in value.items() if k not in ignored}
    return value


def context_semantics(context):
    result = semantic_value(context)
    # This unlabeled list is a health distribution, not player identity/order.
    result['players_hp'] = sorted(result.get('players_hp', []), key=repr)
    return result


def same_ai_context(candidate, current):
    """Strategy data may reuse identical semantics; AI replies still use revision."""
    if not candidate or not current:
        return False
    def get(value, key):
        return value.get(key) if isinstance(value, dict) else getattr(value, key)
    return (get(candidate, 'ready') and get(current, 'ready')
            and get(candidate, 'revision') <= get(current, 'revision')
            and all(get(candidate, key) == get(current, key) for key in
                    ('session', 'generation', 'selection', 'season', 'input_epoch', 'stage', 'phase', 'fingerprint')))
