
export CUDA_VISIBLE_DEVICES=0
# pip3 install -r requirements.txt

python3 llama.py --model /data2/llms/Qwen2.5-3b --inference --quant_pt /data2/xx_llms/LGRQuant_output/stage1_arq_block/true_quant.pth
