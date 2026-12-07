"""ORB correlation dedup — family + super-group membership.

Pure data module. Two levels of correlation dedup applied per trading day:

  LEVEL 1 — FAMILY dedup (underlying-based):
    Keep at most 1 pick per underlying family. Example: TSLA leveraged ETFs
    (TSLL, TSLT, TSLZ, ...) all move on TSLA → treat as one correlated bet.

  LEVEL 2 — SUPER-GROUP dedup (directional):
    Keep at most 1 pick per directional super-group. Example: UVXY + TSLZ +
    MSTZ are DIFFERENT underlying families but ALL bet on "market goes down"
    (all leveraged-short names). Pile-up risk is real — we saw it on 2025-03-06
    and 2025-03-18 in research (3 lev_short picks, all lost together).

Reuse: `symbol_family(sym)` and `symbol_super_group(sym)` return None if the
symbol isn't classified — those are treated as unconstrained (no dedup).

2026-12-04: symbols the static lists do not know (2026 single-stock wrappers from Tradr / Defiance /
GraniteShares / T-REX / Leverage Shares / new Direxion) get family + direction from their fund NAME
(`wrapper_family_from_name`, names in data/research/orb_asset_names.csv + live `register_asset_name`).
Static lists stay authoritative. Env `ORB_NAME_FAMILIES=0` disables the name path (research A/B only).
Spec: docs/orb_wrapper_family_from_name_20261204.md.

2026-12-07 two-tier rule (docs/orb_name_dedup_parity_20261207.md): FAMILY = static FAMILIES, else name-derived, in
BOTH this module and the BT (`study_orb_correlation_filter` imports the static lists from here). SUPER-GROUP = the
static LEVERAGED_SHORT_ALL / LEVERAGED_LONG_ALL ONLY; the name-derived direction joins the super-group only when
`set_name_super_group(True)` (orb.yaml dedup.name_super_group) or env ORB_NAME_SUPER_GROUP=1 — default OFF, because on
12/07 it collapsed 16 inverse wrappers into one lev_short slot (no BT evidence for that rule).

Validated 2026-04-18 through defended pipeline backtest.
"""
from __future__ import annotations

import csv
import logging
import os
import re
from typing import Dict, Iterable, List, Optional, Tuple

from trading.orb_asset_class import WRAPPER_RE, _ANCHOR_STOP

logger = logging.getLogger(__name__)

ASSET_NAMES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data', 'research', 'orb_asset_names.csv')


# ---------------------------------------------------------------------------
# FAMILIES — underlying-based correlation groups
# ---------------------------------------------------------------------------
# Each family = symbols that move on the same underlying. Leveraged ETFs on
# the same asset have correlation ~0.95+. Long + short on same underlying
# are anticorrelated but both FIRE on volatility — take only one at a time.

FAMILIES: Dict[str, List[str]] = {
    # Tesla-related leveraged ETFs
    'tsla_leveraged': ['TSL', 'TSLL', 'TSLR', 'TSLT', 'TSLG', 'TSLS', 'TSLZ', 'TSLQ'],
    # MicroStrategy-related leveraged ETFs
    'mstr_leveraged': ['MSTU', 'MSTX', 'MSTZ', 'SMST', 'MSTP', 'MSTW', 'MSTY', 'FMST'],
    # NVIDIA-related leveraged ETFs
    'nvda_leveraged': ['NVD', 'NVDD', 'NVDQ', 'NVDS', 'NVDX', 'NVDL', 'NVDU'],
    # VIX / volatility products
    'volatility': ['UVXY', 'VXX', 'VIXY', 'SVIX', 'SVXY', 'VMIN', 'VXZ'],
    # SPY leveraged ETFs
    'spy_leveraged': ['SPXL', 'UPRO', 'SPXS', 'SPXU', 'SPDN', 'SH'],
    # QQQ leveraged ETFs
    'qqq_leveraged': ['TQQQ', 'QLD', 'SQQQ', 'PSQ', 'QID'],
    # Semiconductor leveraged ETFs
    'semi_leveraged': ['SOXL', 'SOXS', 'USD', 'SSG', 'MSOX'],
    # Ethereum / crypto leveraged ETFs
    'eth_leveraged': ['ETHT', 'ETHU', 'ETHD', 'ETHL'],
    # Bitcoin leveraged ETFs
    'btc_leveraged': ['BITU', 'BITX', 'BITI'],
    # Bitcoin miners (highly correlated with BTC price)
    'btc_miners': ['MARA', 'RIOT', 'CLSK', 'WULF', 'CIFR', 'BTDR', 'HUT', 'BITF',
                   'CORZ', 'IREN', 'HIVE', 'CAN', 'BTCS', 'GREE'],
    # Quantum computing pack
    'quantum': ['RGTI', 'QBTS', 'IONQ', 'QUBT', 'QMCO', 'QBTSW', 'RGTIW'],
    # Fintech / crypto small-caps
    'crypto_fintech': ['COIN', 'HOOD', 'BKKT', 'BTBT', 'MSTR'],
    # EV / flying car / robotaxi
    'ev_aerial': ['ACHR', 'EVTL', 'JOBY', 'EH', 'BLDE', 'RKLB'],
    # China small-caps (move together on China news)
    'china_smallcap': ['NVNI', 'IREX', 'PTIR', 'SIDU', 'JFIN', 'KC'],
}

# ---------------------------------------------------------------------------
# SUPER-GROUPS — directional correlation across underlyings
# ---------------------------------------------------------------------------
# Leveraged short ETFs all win when the broad market falls, regardless of
# which underlying. Same for leveraged longs. Taking multiple = effectively
# one correlated bet. Super-group dedup catches the 3/6/25 UVXY+TSLZ+SMST
# disaster (all 3 were lev_short, all lost on market rally).

LEVERAGED_SHORT_ALL: List[str] = [
    # Long vol = short market
    'UVXY', 'VXX', 'VIXY',
    # Short TSLA
    'TSLZ', 'TSLS', 'TSLQ',
    # Short MSTR
    'MSTZ', 'SMST',
    # Short NVDA
    'NVD', 'NVDD', 'NVDQ', 'NVDS',
    # Short semi
    'SOXS', 'SSG', 'MSOX',
    # Short QQQ
    'SQQQ', 'PSQ', 'QID',
    # Short SPY
    'SPXS', 'SPXU', 'SPDN', 'SH',
    # Short BTC
    'BITI',
    # Short ETH
    'ETHD',
    # Short biotech
    'LABD',
]

LEVERAGED_LONG_ALL: List[str] = [
    # Short vol = long market
    'SVIX', 'SVXY', 'VMIN',
    # Long TSLA
    'TSLL', 'TSLT', 'TSLR', 'TSLG',
    # Long MSTR
    'MSTU', 'MSTX',
    # Long NVDA
    'NVDL', 'NVDU', 'NVDX',
    # Long semi
    'SOXL', 'USD',
    # Long QQQ
    'TQQQ', 'QLD',
    # Long SPY
    'SPXL', 'UPRO',
    # Long BTC
    'BITU', 'BITX',
    # Long ETH
    'ETHT', 'ETHU', 'ETHL',
    # Long biotech
    'LABU',
]

_LEV_SHORT_SET = set(LEVERAGED_SHORT_ALL)
_LEV_LONG_SET = set(LEVERAGED_LONG_ALL)

# Pre-computed reverse lookup: symbol → family_id.
_SYM_TO_FAMILY: Dict[str, str] = {
    sym: fam_name for fam_name, syms in FAMILIES.items() for sym in syms
}


_NAME_STOP = set(_ANCHOR_STOP) | {
    'TIDAL', 'TRUST', 'II', 'DEFIANCE', 'PROSHARES', 'GRANITESHARES', 'TRADR', 'DIREXION', 'LEVERAGE',
    'SHARES', 'T', 'REX', 'T-REX', 'DAILY', 'TARGET', 'ETF', 'ETN', '1X', '2X', '3X', '1.5X', 'SHORT',
    'LONG', 'BULL', 'BEAR', 'INVERSE', 'ULTRA', 'ULTRASHORT', 'ULTRAPRO', 'AND', 'THE', 'OF'}
_UNDERLYING_ALIAS = {'ANT': 'ANTHROPIC', 'ANTHROPIC': 'ANTHROPIC', 'SK HYNIX': 'SKHYNIX',
                     'SKHY': 'SKHYNIX', 'HYNIX': 'SKHYNIX'}
_SHORT_RE = re.compile(r'\b(Short|Bear|Inverse|UltraShort)\b', re.I)
_LONG_RE = re.compile(r'\b(Long|Bull|Ultra|UltraPro)\b', re.I)
# Underlyings whose leveraged wrappers are NOT a bet on equity-market direction (the super-group's mechanism:
# "lev-short wrappers all win when the market falls"): commodities, rates, FX, volatility. They still get a FAMILY
# (BOIL vs KOLD dedup) but no lev_long / lev_short super-group. Static-list members (UVXY, VXX, ...) are unaffected.
_NO_SUPER_GROUP_TOKENS = {'NATURAL', 'GAS', 'OIL', 'CRUDE', 'GOLD', 'SILVER', 'COPPER', 'PLATINUM', 'URANIUM',
                          'COMMODITY', 'TREASURY', 'TREASURIES', 'BOND', 'BONDS', 'YEN', 'EURO', 'DOLLAR', 'VIX',
                          'VOLATILITY', 'FUTURES'}

_ASSET_NAMES: Optional[Dict[str, str]] = None


def load_asset_names() -> Dict[str, str]:
    """Lazy-load the shared symbol->name map from ASSET_NAMES_PATH (missing file: WARNING once, empty map)."""
    global _ASSET_NAMES
    if _ASSET_NAMES is None:
        names: Dict[str, str] = {}
        try:
            with open(ASSET_NAMES_PATH, newline='', encoding='utf-8') as fh:
                for row in csv.DictReader(fh):
                    if row.get('symbol') and row.get('name'):
                        names[row['symbol']] = row['name']
        except OSError as e:
            logger.warning("orb_correlation: asset-name file %s unreadable (%s) — name-derived "
                           "families disabled until live registers names", ASSET_NAMES_PATH, e)
        _ASSET_NAMES = names
    return _ASSET_NAMES


def register_asset_name(symbol: str, name: Optional[str]) -> None:
    """Add a symbol->name pair to the in-memory map (live use for names the file lacks)."""
    if symbol and name:
        load_asset_names()[symbol] = name


def asset_name(symbol: str) -> Optional[str]:
    """The registered fund name for `symbol`, or None."""
    return load_asset_names().get(symbol)


def wrapper_family_from_name(symbol: str, name: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Derive (family_key, super_group) from a fund name; (None, None) for empty / non-wrapper names.

    Direction: lev_short on Short/Bear/Inverse/UltraShort, else lev_long on Long/Bull/Ultra/UltraPro, else None.
    Family: `name:<underlying>` from the name tokens left after dropping issuer/structure words.
    """
    nm = name if isinstance(name, str) else ''
    if not nm.strip() or not WRAPPER_RE.search(nm):
        return None, None
    group = 'lev_short' if _SHORT_RE.search(nm) else ('lev_long' if _LONG_RE.search(nm) else None)
    toks = [t.strip(',.()') for t in nm.upper().split()]
    if any(t in _NO_SUPER_GROUP_TOKENS for t in toks):
        group = None          # commodity / rates / FX / vol wrapper: family only, no market-direction super-group
    under = ' '.join(t for t in toks if t and t not in _NAME_STOP)
    under = _UNDERLYING_ALIAS.get(under, under)
    fam = f"name:{under.lower().replace(' ', '')}" if under else None
    return fam, group


_NAME_SUPER_GROUP = False


def set_name_super_group(flag: bool) -> None:
    """Switch the name-derived super-group on/off (live engine sets it from orb.yaml dedup.name_super_group)."""
    global _NAME_SUPER_GROUP
    _NAME_SUPER_GROUP = bool(flag)


def name_super_group_on() -> bool:
    """True when name-derived direction may join a super-group. Default OFF: on 2026-12-07 it put every 2026
    single-stock inverse wrapper in `lev_short` and left the production book empty (one slot for 16 names)."""
    return _NAME_SUPER_GROUP or os.environ.get('ORB_NAME_SUPER_GROUP') == '1'


def _name_path_on() -> bool:
    """False when env ORB_NAME_FAMILIES=0 (research A/B toggle)."""
    return os.environ.get('ORB_NAME_FAMILIES', '1') != '0'


def symbol_family(symbol: str) -> Optional[str]:
    """Return the family_id for a symbol, or None if unclassified.

    Example:
        >>> symbol_family('TSLZ')
        'tsla_leveraged'
        >>> symbol_family('AAPL')
        None
    """
    fam = _SYM_TO_FAMILY.get(symbol)
    if fam is None and _name_path_on():
        fam = wrapper_family_from_name(symbol, asset_name(symbol))[0]
    return fam


def symbol_super_group(symbol: str) -> Optional[str]:
    """Return 'lev_short' / 'lev_long' / None.

    Example:
        >>> symbol_super_group('UVXY')
        'lev_short'
        >>> symbol_super_group('TSLL')
        'lev_long'
        >>> symbol_super_group('TSLA')
        None
    """
    if symbol in _LEV_SHORT_SET:
        return 'lev_short'
    if symbol in _LEV_LONG_SET:
        return 'lev_long'
    if _name_path_on() and name_super_group_on():
        return wrapper_family_from_name(symbol, asset_name(symbol))[1]
    return None


def _seed_taken(taken: Iterable[str], by_family: bool, by_super_group: bool):
    """Return (seen_fam, seen_sup, holder_fam, holder_sup) pre-populated from `taken`.

    Only the dimensions that are switched on are seeded. The holder maps record
    which symbol first claimed each family / super-group (for `dedup_dropped`).
    """
    seen_fam, seen_sup = set(), set()
    holder_fam: Dict[str, str] = {}
    holder_sup: Dict[str, str] = {}
    for sym in taken:
        fam = symbol_family(sym) if by_family else None
        sup = symbol_super_group(sym) if by_super_group else None
        if fam is not None:
            seen_fam.add(fam)
            holder_fam.setdefault(fam, sym)
        if sup is not None:
            seen_sup.add(sup)
            holder_sup.setdefault(sup, sym)
    return seen_fam, seen_sup, holder_fam, holder_sup


def dedup_candidates(ranked_symbols: List[str],
                     max_keep: int,
                     by_family: bool = True,
                     by_super_group: bool = True,
                     taken: Iterable[str] = ()) -> List[str]:
    """Walk a ranked list, keeping at most 1 per family AND 1 per super-group.

    Args:
        ranked_symbols: symbols in rank order (best first).
        max_keep: stop after this many kept.
        by_family: if True, apply family dedup.
        by_super_group: if True, apply super-group dedup.
        taken: symbols that already hold a slot today (entered, open, vetoed).
            Their family / super-group (when the matching flag is on) are
            marked seen BEFORE the walk, so a later burst cannot pick a second
            member of a group the BT would have deduped by ranking the whole
            day once.

    Returns:
        Pruned list in input order, up to max_keep items.

    Example:
        >>> dedup_candidates(['UVXY', 'TSLZ', 'AAPL', 'MSFT'], 3)
        ['UVXY', 'AAPL', 'MSFT']
        # UVXY wins; TSLZ dropped (same lev_short super-group as UVXY);
        # AAPL, MSFT unrestricted.
        >>> dedup_candidates(['UVXY', 'CRCD'], 2, taken=['NVDQ'])
        ['CRCD']
        # 2026-11-24: NVDQ already held lev_short, so UVXY is dropped.
    """
    if max_keep <= 0:
        return []
    seen_fam, seen_sup, _, _ = _seed_taken(taken, by_family, by_super_group)
    kept: List[str] = []
    for sym in ranked_symbols:
        fam = symbol_family(sym) if by_family else None
        sup = symbol_super_group(sym) if by_super_group else None
        if fam is not None and fam in seen_fam:
            continue
        if sup is not None and sup in seen_sup:
            continue
        if fam is not None:
            seen_fam.add(fam)
        if sup is not None:
            seen_sup.add(sup)
        kept.append(sym)
        if len(kept) >= max_keep:
            break
    return kept


def dedup_dropped(ranked_symbols: List[str],
                  kept: List[str],
                  taken: Iterable[str] = (),
                  by_family: bool = True,
                  by_super_group: bool = True) -> Dict[str, str]:
    """Explain why each ranked symbol not in `kept` was dropped (logging support only).

    Returns {symbol: reason} with reason "family <f> held by <holder>",
    "super-group <sg> held by <holder>" (holder = earlier kept or taken symbol)
    or "beyond max_keep".

    Example:
        >>> dedup_dropped(['UVXY', 'CRCD'], ['CRCD'], taken=['NVDQ'])
        {'UVXY': 'super-group lev_short held by NVDQ'}
    """
    _, _, holder_fam, holder_sup = _seed_taken(taken, by_family, by_super_group)
    kept_set = set(kept)
    out: Dict[str, str] = {}
    for sym in ranked_symbols:
        fam = symbol_family(sym) if by_family else None
        sup = symbol_super_group(sym) if by_super_group else None
        if sym in kept_set:
            if fam is not None:
                holder_fam.setdefault(fam, sym)
            if sup is not None:
                holder_sup.setdefault(sup, sym)
            continue
        if sup is not None and sup in holder_sup:
            out[sym] = f"super-group {sup} held by {holder_sup[sup]}"
        elif fam is not None and fam in holder_fam:
            out[sym] = f"family {fam} held by {holder_fam[fam]}"
        else:
            out[sym] = "beyond max_keep"
    return out
