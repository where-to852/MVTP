import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path
from torch.utils.data import Dataset, DataLoader

from PIL import Image
import math
token_list = []


def resolve_image_path(image_folder, image_file):
    image_path = os.path.join(image_folder, image_file)
    if os.path.exists(image_path):
        return image_path

    # Some local eval datasets omit the intermediate `images/` directory that
    # exists in upstream manifests, notably MME.
    compact_image_path = os.path.join(image_folder, image_file.replace("/images/", "/"))
    if compact_image_path != image_path and os.path.exists(compact_image_path):
        return compact_image_path

    return image_path

def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


# Custom dataset class
class CustomDataset(Dataset):
    def __init__(self, questions, image_folder, tokenizer, image_processor, model_config):
        self.questions = questions
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config

    def __getitem__(self, index):
        line = self.questions[index]
        image_file = line["image"]
        qs = line["text"]
        if self.model_config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        image = Image.open(resolve_image_path(self.image_folder, image_file)).convert('RGB')
        # Retrieve image tensor and padding mask
        processed = process_images([image], self.image_processor, self.model_config, return_padding_mask=True)
        if isinstance(processed, tuple):
            image_tensor = processed[0][0]  # First element is the image list
            padding_mask = processed[1][0] if processed[1] else None  # Second element is the mask list
            # Ensure padding_mask is a 2D numpy array
            if padding_mask is not None:
                if isinstance(padding_mask, torch.Tensor):
                    # Convert tensor to numpy if needed
                    padding_mask = padding_mask.cpu().numpy()
                # padding_mask should now be an [H, W] numpy array
        else:
            # Backward compatibility
            image_tensor = processed[0]
            padding_mask = None

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')

        return input_ids, image_tensor, padding_mask

    def __len__(self):
        return len(self.questions)


# DataLoader
def create_data_loader(questions, image_folder, tokenizer, image_processor, model_config, batch_size=1, num_workers=4):
    assert batch_size == 1, "batch_size must be 1"
    dataset = CustomDataset(questions, image_folder, tokenizer, image_processor, model_config)
    data_loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    return data_loader


def eval_model(args):
    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, args.model_base, model_name)

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    if 'plain' in model_name and 'finetune' not in model_name.lower() and 'mmtag' not in args.conv_mode:
        args.conv_mode = args.conv_mode + '_mmtag'
        print(f'It seems that this is a plain model, but it is not using a mmtag prompt, auto switching to {args.conv_mode}.')

    data_loader = create_data_loader(questions, args.image_folder, tokenizer, image_processor, model.config)

    for batch_data, line in tqdm(zip(data_loader, questions), total=len(questions)):
        # Unpack batch including optional padding mask
        if len(batch_data) == 3:
            input_ids, image_tensor, padding_mask = batch_data
        else:
            # Backward compatibility
            input_ids, image_tensor = batch_data
            padding_mask = None
            
        idx = line["question_id"]
        cur_prompt = line["text"]

        input_ids = input_ids.to(device='cuda', non_blocking=True)

        with torch.inference_mode():
            # Temporarily attach padding_mask to the vision tower
            vision_tower = model.get_model().get_vision_tower()
            if hasattr(vision_tower, 'set_padding_mask') and padding_mask is not None:
                vision_tower.set_padding_mask(padding_mask)
            
            output_ids = model.generate(
                input_ids,
                images=image_tensor.to(dtype=torch.float16, device='cuda', non_blocking=True),
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                use_cache=True)
            
            # Clear padding_mask
            if hasattr(vision_tower, 'clear_padding_mask'):
                vision_tower.clear_padding_mask()

        input_token_len = input_ids.shape[1]
        n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
        if n_diff_input_output > 0:
            print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
        outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
        outputs = outputs.strip()

        ans_id = shortuuid.uuid()
        ans_file.write(json.dumps({"question_id": idx,
                                   "prompt": cur_prompt,
                                   "text": outputs,
                                   "answer_id": ans_id,
                                   "model_id": model_name,
                                   "metadata": {}}) + "\n")
        # ans_file.flush()
    ans_file.close()
    
    # === Token statistics summary (if enabled) ===
    try:
        import sys
        sys.path.insert(0, 'ablation_experiments')
        from core.token_statistics import print_token_statistics_summary, get_token_batch_count, save_token_statistics_summary
        
        sample_count = get_token_batch_count()
        if sample_count > 0:
            # Detect baseline vs configured mode
            is_baseline = not bool(os.environ.get('ABLATION_CONFIG'))
            mode_text = "baseline" if is_baseline else "configured"
            
            print(f"\n{'='*60}")
            print(f"Token statistics summary ({mode_text}, model_vqa_loader)")
            print(f"{'='*60}")
            print_token_statistics_summary()
            
            # Save token statistics to results directory
            output_dir = 'ablation_experiments/results'
            os.makedirs(output_dir, exist_ok=True)
            save_file = f'{output_dir}/token_stats_{os.path.basename(args.answers_file).replace(".jsonl", "")}.json'
            save_token_statistics_summary(save_file)
            print(f'Token statistics saved to: {save_file}')
        else:
            print('No token statistics collected; verify that the statistics collector is active.')
    except ImportError:
        print('Token statistics module not found; skipping summary.')
    except Exception as e:
        print(f'Failed to export token statistics: {e}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--conv-mode", type=str, default="vicuna_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    
    args = parser.parse_args()

    eval_model(args)
