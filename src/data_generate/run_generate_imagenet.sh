for g in 1 2 3 4
do
python generate_data.py 		\
		--model=resnet18 	 \
		--batch_size=256 		\
		--test_batch_size=512 \
		--group=$g \
		--beta=0.1 \
		--gamma=0.5 \
		--save_path_head=../data/imagenet \
done

# ==============================================================================
# 사용 예시: 타겟 클래스 지정 + PNG 저장
# ==============================================================================
#
# 특정 클래스만 생성 (예: golden retriever=207, tabby cat=281, sports car=817):
# python generate_data.py \
#		--model=resnet18 \
#		--batch_size=256 \
#		--test_batch_size=512 \
#		--group=1 \
#		--beta=0.1 \
#		--gamma=0.5 \
#		--save_path_head=../data/imagenet \
#		--target_classes="207,281,817"
#
# PNG 이미지도 함께 저장:
# python generate_data.py \
#		--model=resnet18 \
#		--batch_size=256 \
#		--test_batch_size=512 \
#		--group=1 \
#		--beta=0.1 \
#		--gamma=0.5 \
#		--save_path_head=../data/imagenet \
#		--target_classes="207,281,817" \
#		--save_png
#
# 단일 클래스만 생성:
# python generate_data.py \
#		--model=resnet18 \
#		--batch_size=256 \
#		--test_batch_size=512 \
#		--group=1 \
#		--beta=0.1 \
#		--gamma=0.5 \
#		--save_path_head=../data/imagenet \
#		--target_classes="243" \
#		--save_png
