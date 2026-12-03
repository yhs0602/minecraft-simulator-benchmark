# python -m experiments.craftground_exp --mode zerocopy --image_width 64x64 --load simulation --port 8001
# python -m experiments.craftground_exp --mode zerocopy --image_width 64x64 --load simulation --port 8002
# python -m experiments.craftground_exp --mode zerocopy --image_width 64x64 --load render --port 8003
# python -m experiments.craftground_exp --mode zerocopy --image_width 64x64 --load render --port 8004
# python -m experiments.craftground_exp --mode zerocopy --image_width 64x64 --load ppo --port 8005
# python -m experiments.craftground_exp --mode zerocopy --image_width 64x64 --load ppo --port 8006
# python -m experiments.craftground_exp --mode zerocopy --image_width 64x64 --load render_ppo --port 8007
# python -m experiments.craftground_exp --mode zerocopy --image_width 64x64 --load render_ppo --port 8008
# python -m experiments.craftground_exp --mode zerocopy --image_width 640x360 --load simulation --port 8009
# python -m experiments.craftground_exp --mode zerocopy --image_width 640x360 --load simulation --port 8010
# python -m experiments.craftground_exp --mode zerocopy --image_width 640x360 --load render --port 8011
# python -m experiments.craftground_exp --mode zerocopy --image_width 640x360 --load render --port 8012
# python -m experiments.craftground_exp --mode zerocopy --image_width 640x360 --load ppo --port 8013
# python -m experiments.craftground_exp --mode zerocopy --image_width 640x360 --load ppo --port 8014
# python -m experiments.craftground_exp --mode zerocopy --image_width 640x360 --load render_ppo --port 8015
# python -m experiments.craftground_exp --mode zerocopy --image_width 640x360 --load render_ppo --port 8016

# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load simulation --port 8001
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load simulation --port 8002
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render --port 8003
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render --port 8004
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load ppo --port 8005
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load ppo --port 8006
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render_ppo --port 8007
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render_ppo --port 8008
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load simulation --port 8009
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load simulation --port 8010
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load render --port 8011
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load render --port 8012
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load ppo --port 8013
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load ppo --port 8014
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load render_ppo --port 8015
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load render_ppo --port 8016

# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load sbx-ppo --port 8005 --device mps
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load sbx-ppo --port 8006 --device mps
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render_sbx-ppo --port 8007 --device mps
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render_sbx-ppo --port 8008 --device mps
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load sbx-ppo --port 8013 --device mps
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load sbx-ppo --port 8014 --device mps
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load render_sbx-ppo --port 8015 --device mps
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load render_sbx-ppo --port 8016 --device mps
python -m experiments.craftground_exp --mode raw --image_width 64x64 --load sbx-ppo --port 8015 --device cpu
python -m experiments.craftground_exp --mode raw --image_width 64x64 --load sbx-ppo --port 8016 --device cpu
python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render_sbx-ppo --port 8017 --device cpu
python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render_sbx-ppo --port 8018 --device cpu
python -m experiments.craftground_exp --mode raw --image_width 640x360 --load sbx-ppo --port 8023 --device cpu
python -m experiments.craftground_exp --mode raw --image_width 640x360 --load sbx-ppo --port 8024 --device cpu
python -m experiments.craftground_exp --mode raw --image_width 640x360 --load render_sbx-ppo --port 8025 --device cpu
python -m experiments.craftground_exp --mode raw --image_width 640x360 --load render_sbx-ppo --port 8026 --device cpu