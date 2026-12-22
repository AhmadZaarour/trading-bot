"""Select, inspect and edit strategy profiles for the current session."""

from cli.prompts import choose, confirm
from strategy.profiles import PROFILES, make_profile, parse_profiles, registry


LABELS = {
    "corrected": "Correct candle and level order",
    "min_rr": "Minimum reward/risk",
    "adx_min": "Minimum ADX (0–100)",
    "vol_mult": "Volume multiplier",
    "score_min": "Minimum score (0–0.95)",
    "allow_range": "Allow range setups",
    "require_above_ema200": "Require price above EMA 200",
    "require_trend": "Require trend",
}


def describe(profile):
    values = ", ".join(f"{k}={v}" for k, v in profile.parameters)
    return f"{profile.strategy} ({values})"


def edit_profile(editor, market):
    name = getattr(editor.current.strategy, market)
    custom = dict(editor.current.custom_profiles)
    draft = registry(editor.current.custom_profiles)[market][name]
    while True:
        labels = [f"{LABELS[key]:<34} {value}" for key, value in draft.parameters]
        labels.append("Create and select a new profile")
        if name in custom:
            labels.append(f"Update {name} for all its uses")
        action = choose(f"{name} · {draft.strategy}", labels, "Cancel")
        if not action:
            return
        if action <= len(draft.parameters):
            key, old = draft.parameters[action - 1]
            raw = input(f"{LABELS[key]}{' (y/n)' if type(old) is bool else ''} (Enter to cancel) > ").strip()
            if not raw:
                continue
            try:
                if type(old) is bool:
                    if raw.lower() not in ("y", "yes", "n", "no"):
                        raise ValueError("Enter y or n")
                    new = raw.lower() in ("y", "yes")
                else:
                    new = float(raw)
                draft = make_profile(draft.strategy, dict(draft.parameters) | {key: new})
            except ValueError as exc:
                print(f"Unchanged. {exc}")
            continue

        if action == len(draft.parameters) + 1:
            target = input("New profile name (Enter to cancel) > ").strip()
            if not target:
                continue
            if target in custom:
                print("That name is already in use.")
                continue
        else:
            target = name
        spec = {target: draft.to_dict()}
        try:
            parse_profiles(spec)
        except ValueError as exc:
            print(exc)
            continue
        editor.change({"custom_profiles": spec, "strategy": {market: target}})
        return


def strategy_menu(editor):
    markets = list(PROFILES)
    while True:
        names = [getattr(editor.current.strategy, market) for market in markets]
        labels = [f"Select {market} profile   {name}" for market, name in zip(markets, names)]
        labels.extend(f"View or edit {market} parameters" for market in markets)
        labels.append("Remove a custom profile")
        action = choose("Strategy profiles", labels)
        if not action:
            return
        if action <= len(markets):
            market = markets[action - 1]
            profiles = list(registry(editor.current.custom_profiles)[market])
            selected = choose(f"{market.title()} profile", profiles)
            if selected:
                editor.change({"strategy": {market: profiles[selected - 1]}})
        elif action <= 2 * len(markets):
            edit_profile(editor, markets[action - len(markets) - 1])
        else:
            custom = list(dict(editor.current.custom_profiles))
            if not custom:
                print("No custom profiles.")
                continue
            selection = choose("Remove a profile", custom)
            if selection:
                name = custom[selection - 1]
                if name in names:
                    print("Select another profile first.")
                elif confirm(f"Remove {name} from this session?"):
                    editor.change({"custom_profiles": {name: None}})
