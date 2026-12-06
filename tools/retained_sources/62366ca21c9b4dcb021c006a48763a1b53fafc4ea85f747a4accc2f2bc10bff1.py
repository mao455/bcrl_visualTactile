"""Apply only once no frozen-source worker remains; no model/loss math changes."""
from pathlib import Path

def edit(path, pairs):
 p=Path(path);s=p.read_text()
 for old,new in pairs:
  if s.count(old)!=1:raise ValueError((path,old,s.count(old)))
  s=s.replace(old,new)
 p.write_text(s)
edit('visuotactile/paired_training_decks.py',[
 ("DECK_VERSION = 'paired_complete_group_decks_v1'", "DECK_VERSION = 'paired_complete_group_decks_v1'\nFINITE_DECK_VERSION = 'paired_complete_group_decks_finite_v1'"),
 ('epochs=60, seed=2026111404):','epochs=60, seed=2026111404, finite=False, minimum_updates_per_epoch=None):'),
 ("if type(epochs) is not int or epochs != 60 or type(seed) is not int:\n        raise ValueError('Register60 complete paired epochs and integer schedule seed')", "if (type(finite) is not bool or type(epochs) is not int or type(seed) is not int\n            or not (1 <= epochs <= 8 if finite else epochs == 60)\n            or minimum_updates_per_epoch is not None and (not finite or type(minimum_updates_per_epoch) is not int or minimum_updates_per_epoch < 1)):\n        raise ValueError('Register60 complete epochs, or explicit finite1..8epoch diagnostic and positive actual-update minimum')"),
 ('decks[role] = dict(version=DECK_VERSION, role=role, epochs=epochs, seed=seed,','decks[role] = dict(version=FINITE_DECK_VERSION if finite else DECK_VERSION, role=role, epochs=epochs, seed=seed,'),
 ("budget = max(sum(group_updates(g, masks[r]) for g in gs) for r,d in decks.items() for gs in d['epoch_groups'])", "budget = max(sum(group_updates(g, masks[r]) for g in gs) for r,d in decks.items() for gs in d['epoch_groups'])\n    budget = max(budget, minimum_updates_per_epoch or 0)"),
 ("if (not isinstance(deck, dict) or deck.get('version') != DECK_VERSION", "if (not isinstance(deck, dict) or deck.get('version') not in (DECK_VERSION, FINITE_DECK_VERSION)"),
 ("or deck.get('epochs') != 60 or type(deck.get('seed')) is not int", "or type(deck.get('epochs')) is not int\n            or not (1 <= deck['epochs'] <= 8 if deck.get('version') == FINITE_DECK_VERSION else deck['epochs'] == 60)\n            or type(deck.get('seed')) is not int"),
 ("if (len(deck['epoch_groups']) != 60 or len(deck['base_group_counts']) != 60\n            or len(deck['epoch_multiplicities']) != 60 or len(deck.get('epoch_group_updates', [])) != 60", "if (len(deck['epoch_groups']) != deck['epochs'] or len(deck['base_group_counts']) != deck['epochs']\n            or len(deck['epoch_multiplicities']) != deck['epochs'] or len(deck.get('epoch_group_updates', [])) != deck['epochs']"),
 ("raise ValueError('Exactly60 positive fixed-update epoch group decks required')", "raise ValueError('Exact registered positive fixed-update epoch group decks required')")])
edit('tools/tight_fresh_backend.py',[
 ("if epochs != 60:\n            raise ValueError('Paired rear requires60 complete registered epochs')", "if epochs != paired_group_deck.get('epochs'):\n            raise ValueError('Paired rear epoch count differs from registered complete decks')"),
 ("v.update(paired_group_deck=paired_group_deck,minimum_control_tick_epochs=60,\n            comparison_control_tick_epochs=[60])", "v.update(paired_group_deck=paired_group_deck,minimum_control_tick_epochs=epochs,\n            comparison_control_tick_epochs=[epochs])\n        if paired_group_deck['version'] == 'paired_complete_group_decks_finite_v1':\n            from visuotactile.effective_exposure import profile as exposure_profile\n            v['effective_exposure'] = exposure_profile()\n            v['selection'] = 'Explicit finite diagnostic; owner deploys preregistered final update; actual exposure recorded without50step eligibility claim'")])
edit('visuotactile/anchor_continue.py',[
 ("if disposable or strata or window is None or extension or v.get('matched_update_stop') or formal_epochs!=60 or v['microbatch']!=4:", "if disposable or strata or window is None or extension or v.get('matched_update_stop') or formal_epochs!=paired_deck.get('epochs') or v['microbatch']!=4:"),
 ("from .effective_exposure import validate as validate_exposure_policy, Ledger\n    exposure_policy", "finite_deck = paired_deck is not None and paired_deck['version'] == 'paired_complete_group_decks_finite_v1'\n    from .effective_exposure import validate as validate_exposure_policy, Ledger\n    exposure_policy"),
 ("row['selection_eligible']=not exposure_policy or row['effective_exposure']['eligible']", "row['selection_eligible']=finite_deck or not exposure_policy or row['effective_exposure']['eligible']"),
 ("if epoch!=60 or next_group!=len(paired_deck['epoch_groups'][-1]) or updates!=60*paired_deck['updates_per_epoch']:", "if epoch!=paired_deck['epochs'] or next_group!=len(paired_deck['epoch_groups'][-1]) or updates!=paired_deck['epochs']*paired_deck['updates_per_epoch']:"),
 ("if not selected_exposure['eligible']:raise ValueError('Selected rear fails actual exposure minimum')", "if not selected_exposure['eligible'] and not finite_deck:raise ValueError('Selected rear fails actual exposure minimum')"),
 ("primary_visits={i:60*n for i,n in paired_deck['base_multiplicities'].items()}", "primary_visits={i:paired_deck['epochs']*n for i,n in paired_deck['base_multiplicities'].items()}"),
 ("paired_decks_complete=epoch==60 and next_group==len(paired_deck['epoch_groups'][-1])", "paired_decks_complete=epoch==paired_deck['epochs'] and next_group==len(paired_deck['epoch_groups'][-1]),\n            finite_diagnostic=finite_deck, fifty_step_requirement_applied=not finite_deck")])
print('Finite opt-in implemented; historical60epoch defaults unchanged')
