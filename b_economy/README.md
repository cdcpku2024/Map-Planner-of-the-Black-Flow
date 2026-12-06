# B 工作包：节点结算与经济

对应规则 v1.4 的第 6、7、8、11 节。负责战斗、不期而遇、商店、零件与背包的结算，以及参数表。

## 文件

| 文件 | 内容 |
| --- | --- |
| `config.yaml` | 参数表初值，对应规则第 11 节 |
| `config.py` | 读取配置 |
| `state.py` | 零件、背包、玩家状态，移动成长与零件使用 |
| `combat.py` | 战斗结算 |
| `events.py` | 不期而遇 |
| `shop.py` | 商店 |
| `tests/` | 单元测试，数值取自规则文档 |

## 状态字段约定

B 的函数直接修改传入的 `state`，需要以下字段：

- `hp`、`max_hp`、`power`、`silver`；
- `bag`：`Backpack`，其 `parts` 是 `Part` 列表；
- `layer`：1 或 2；
- `alive`：战斗结算会写这个字段。

`PlayerState` 是给测试用的最小实现。A 的 `State` 只要有同名字段就能直接传入，不必继承或转换。

零件统一用 `Part` 表示：`kind`、`uses_left`（仅加工品）、`valuation`（仅自然物）。多件自然物各占一个 `Part`，成长互不影响。

## A 需要调用的位置

- 每次移动后（普通移动、标准引擎、喷气背包都算一步）：`on_move(state, config)`。
- 进入战斗节点：`resolve_combat(state, difficulty, config)`。
- 进入不期而遇：`resolve_event(state, config, rng, discard_index)`。`discard_index` 表示背包满时丢弃哪一件；不传即放弃新零件。`rng` 传 `random.Random(seed)` 可以复现结果。
- 使用标准引擎或喷气背包：`use_part(state, index)`。这里只扣使用次数，AP 和位置由 A 处理。
- 商店：地图加载时用 `Shop(config, shelf_kinds)` 建好；进入时 `enter()`，买卖不消耗 AP。货架在第一次进入前不应对策略公开，这一点由 A 控制。

## 运行测试

在仓库根目录执行：

```bash
python -m pytest b_economy/tests -q
```

## 待定

- 背包满时事件给零件的默认处理是“放弃”，只有调用方显式给出 `discard_index` 才会丢弃后再拾取。需要和 A、C 确认动作接口怎么表达这个选择。
- 货架内容由地图模板指定，`Shop` 只负责按给定种类建货架和计价；模板格式等 D 定。
- 事件概率、商店库存、自然物买卖价的校准，等 D 的实验脚本能跑起来再做。
