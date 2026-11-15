# Co-op scaling in Brotato 1.2.0.x

How the game changes a wave with the number of players. Read from the scripts of game build 26406319
(version 1.2.0.1, Steam) and checked against the Steam version 1.2.0.3: the constants in `coop_service.tscn` and
`coop_service.gd` and every function named below are the same in both. File and function names refer to the game's own scripts; no game
code is reproduced here. Every CPU teammate counts as a player, exactly like a human.

## Factors

`n` is the number of players (`RunData.get_player_count()`), 1 to 4. The three per-player constants are set on the
`CoopService` node in `singletons/coop_service.tscn` (the script defaults in `singletons/coop_service.gd` are 0):

| per extra player | value |
| --- | --- |
| `additional_enemies_per_coop_player` | 0.3 |
| `additional_enemy_health_per_coop_player` | 0.3 |
| `additional_enemy_damage_per_coop_player` | 0.08 |

| players | enemies spawned | enemy HP | enemy damage | enemy cap on the map | material per drop | material per player |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | ×1.00 | ×1.00 | ×1.00 | ×1.000 | ×1.00 | ×1.00 |
| 2 | ×1.30 | ×1.30 | ×1.08 | ×1.125 | ×1.43 | ×0.93 |
| 3 | ×1.60 | ×1.60 | ×1.16 | ×1.250 | ×1.70 | ×0.91 |
| 4 | ×1.90 | ×1.90 | ×1.24 | ×1.375 | ×1.88 | ×0.89 |

- **Enemies spawned** (`global/entity_spawner.gd`, `on_group_spawn_timing_reached`): every enemy entry of a wave group gets
  `+ 0.3 · (n − 1)` of its rolled count, before the "number of enemies" item effects. Loot groups (the loot alien)
  and neutrals (trees) are not scaled by players.
- **Enemy cap** (`global/entity_spawner.gd`, `on_group_spawn_timing_reached`): the wave's `max_enemies` grows by one
  eighth per extra player; when a group spawns above the cap, random enemies are removed without loot.
- **Enemy HP and damage** (`singletons/entity_service.gd`, `get_final_enemy_health` and `get_final_enemy_damage`):
  a factor `1 + 0.3 · (n − 1)` for HP and `1 + 0.08 · (n − 1)` for damage, multiplied with the danger, accessibility,
  item-effect and endless factors.
- **Material per drop** (`main.gd`, `get_gold_value`, with `CoopService.get_coop_materials_factor`): the value of each
  drop grows by `0.8 · (n / (1 + 0.3 · (n − 1)) − 1)`. Together with the extra enemies a wave drops about
  ×1.86, ×2.72 and ×3.58 of the solo amount with 2, 3 and 4 players; per player that is the last column.
- **Who gets the material** (`main.gd`, `on_gold_picked_up`): a picked-up drop is split one unit at a time in turn
  over all players, for materials and XP alike, so it does not matter who picks it up. Pickup effects of items
  (healing, damage, reloads) still apply to the player who picked it up.

The columns are the factors from player count alone; danger, endless waves and item effects multiply on top of them.

## How the CPU teammates deal with it

`helper` (movement) does not use the scaling factors; it plays from the state the bridge sends, which already holds
the extra and tougher enemies. Co-op shows up in `helper` (`HelperMove` in `harness/policies.py`) in these places,
all driven by the `allies` list the bridge sends in co-op:

- a cost for standing within 350 px of another living player (`ALLY_W`, `ALLY_D`, inherited from `HeurMove2Br`),
  so the team spreads out, and a veto on directions that approach a player within `ALLY_V` (200 px);
- a target is dropped when another living CPU stands closer to it than `RESV_K` (0.8) × its own distance, so two
  CPUs do not chase the same enemy or material cluster;
- `YIELD_FRUIT`: a healing fruit next to a weaker human is left for that human.

Since pickups are split evenly, `helper` does not need to share materials explicitly. The co-op variant `heur3`
(`HeurMove3`) also gives each living player a vertical strip of the map for materials and exploration
(`HeurMove3._strip`).

The `heur2` shop (`HeurShop2`) takes the team size from the movement message (1 + number of allies, `team_n`,
switch `COOP_TEAM`). The game sums the "enemy" item effects over all players (enemy HP, damage and count) and
averages curse, so with 2 or more players `heur2` prices such items by the team size; in co-op it also rerolls only
when the cheapest item of the current offer stays affordable afterwards (`RR_KEEP`). Solo games are unchanged.

The headless series behind the results in the README are teams of CPUs only (2, 3 or 4 players), so they play with
the same factors as a mixed team of the same size.
