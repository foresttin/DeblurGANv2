#!/bin/bash
# RQ3 smoke test: 50 images, dir_a000_l21, all methods (+ eval-mode generator as a design check)
cd /root/DeblurGANv2
PY=/root/envs/deblurgan/bin/python
OUT=experiments/rq3/smoke
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -lms 500 > $OUT/gpu_log.csv &
MON=$!
C="dir_a000_l21 dir_a090_l21"
for spec in "none|" "v2_mobilenet|--g_name fpn_mobilenet --weights weights/fpn_mobilenet.h5" \
            "v2_inception|--g_name fpn_inception --weights weights/fpn_inception.h5" \
            "v2_mobilenet_evalmode|--g_name fpn_mobilenet --weights weights/fpn_mobilenet.h5 --g_eval_mode" \
            "v2_inception_evalmode|--g_name fpn_inception --weights weights/fpn_inception.h5 --g_eval_mode"; do
  tag=${spec%%|*}; args=${spec#*|}
  s=$(date +%s.%N)
  $PY scripts/evaluate.py --model_tag $tag $args --conditions $C --limit 50 --out $OUT --no_save_restored 2>&1 | grep -v "it/s\]" > $OUT/log_$tag.txt
  e=$(date +%s.%N)
  echo "$tag $(python3 -c "print(round($e-$s,1))")" >> $OUT/wall_seconds.txt
done
kill $MON
