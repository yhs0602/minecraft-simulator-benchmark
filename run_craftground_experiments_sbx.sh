count=3
for i in $(seq $count); do

# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load sbx-ppo --port 8001
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load sbx-ppo --port 8002
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load sbx-ppo --port 8003
python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render_sbx-ppo --port 8004
python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render_sbx-ppo --port 8005
python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render_sbx-ppo --port 8006
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load sbx-ppo --port 8006
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load sbx-ppo --port 8007
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load render_sbx-ppo --port 8008
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load render_sbx-ppo --port 8009

# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load sbx-ppo --device cpu --port 8010
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load sbx-ppo --device cpu --port 8011
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load sbx-ppo --device cpu --port 8012
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render_sbx-ppo --device cpu --port 8013
# python -m experiments.craftground_exp --mode raw --image_width 64x64 --load render_sbx-ppo --device cpu --port 8014
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load sbx-ppo --device cpu --port 8015
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load sbx-ppo --device cpu --port 8016
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load render_sbx-ppo --device cpu --port 8017
# python -m experiments.craftground_exp --mode raw --image_width 640x360 --load render_sbx-ppo --device cpu --port 8018

done