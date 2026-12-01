# 模型来源

`assets/lever_door.xml` 改编自 robosuite 1.5.2 的
[`robosuite/models/assets/objects/door_lock.xml`](https://github.com/ARISE-Initiative/robosuite/blob/v1.5.2/robosuite/models/assets/objects/door_lock.xml)。
沿用上游的桌面门板尺寸和惯性参数，在本项目中重建了门框、双侧圆座执手、带斜面的滑舌、扣板和铰链位置。
上游 XML 注明机构源自 [mj_envs](https://github.com/vikashplus/mj_envs/tree/master/mj_envs/hand_manipulation_suite/assets)。

`environment.py` 继承 robosuite 的 `Door`，场景组合方式参考该版本的 `Door._load_model()`。
robosuite 的许可及随附声明保存在 [LICENSE.robosuite](LICENSE.robosuite)。

这是用于任务开发的简化台架模型，尺寸、惯量与摩擦参数尚未根据真实门锁标定。
把手下压行程约 40°，滑舌行程 19 mm。单向传动使用 MuJoCo 固定肌腱的长度下限近似，设计传动比为 26 mm/rad，允许关门时独立压回斜舌。这里只模拟通道门执手的弹簧斜舌，未建模钥匙与反锁锁栓。
