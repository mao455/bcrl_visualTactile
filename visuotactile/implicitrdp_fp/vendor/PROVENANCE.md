ImplicitRDP https://github.com/Chen-Wendi/ImplicitRDP
Reference ec03623bd5965435a53f6bcf1a2e857e2dff688a

model/diffusion/transformer_for_diffusion.py SHA256 8140249bf6692ed070163456d2ce3a5dd63f101c9971e803f141e26d03c8cc2b
model/diffusion/transformer_utils.py SHA256 351a576f4a99b6a32be8ad82a2e3ad2edc530d030b8431b552838d8a7ea32bc8
model/diffusion/positional_embedding.py SHA256 2266c75ecc9c9ac8ca126839d39a7bafbdd7af8800d6de903f66815e64cc366c
model/common/module_attr_mixin.py SHA256 658dececa20f7628960fc1a8db89e4be3693e1bba47f63d1ff8a4faa2d481e45
model/force/rnn.py SHA256 dd7bd18e9305215db9cde3152aa26874b9859ca27cb81aa2fb53d8f604cb0751
model/diffusion/ema_model.py SHA256 d011d2def297b98449a04e53ab7f501450d4c9b3350ccf65a3ec8a05cd1dd3dc

Changes: local imports; explicit missing-memory padding mask; removed disk-writing diagnostics with single-camera 98/100/102 slices. Causal attention, transformer and initialization retained. Task-specific RGB encoder uses torchvision ResNet34 with identical GN groups, three independent backbones; letterboxing replaces center cropping. No upstream robot runtime is installed.

The public Flip script overrides YAML epsilon/3e-4 with v_prediction/1e-4. FP preprocessing uses next TCP pose+wrench, while this transfer uses executed 29D joint target and next observed 15D local net force. Training rotation [-5,5] and ColorJitter(.3,.4,.5,.08) are retained; rotation expands then resizes the padded canvas to avoid cutting off side fingers. The paper text describes ResNet18, but the requested fixed public script uses ResNet34, which is followed here. Epoch600 is formal only.
