for lr in 0.001
do
for C in 1
do
for eps in {4,}
do
for seed in {1..10}
do
for seed_part in {1..100}
do
for dataset in fmnist_mnist #fmnist_mnist
do
for log_dir in logs
do
for adv_mode in etcv #pgd
do

python main.py --eps $eps \
                --lr $lr \
                --log_dir $log_dir \
                --C $C \
                --seed $seed \
                --seed_part $seed_part \
                --dataset $dataset \
                --adv_mode $adv_mode
done
done
done
done
done
done
done
done
