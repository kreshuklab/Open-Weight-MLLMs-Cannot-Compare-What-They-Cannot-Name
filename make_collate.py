import PIL.Image

def make_collate_fn(processor, instruction, example, task, enable_thinking=False):
    if (example==False):
        def collate(batch):
            images = [b["image"] for b in batch]
            prompts = [b["prompt"] for b in batch]
            gts = [b["gt"] for b in batch]
            messages_list = []
            for im, p in zip(images, prompts):
                messages_list.append([
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": [
                        {"type": "image", "image": im},
                        {"type": "text", "text": p},
                    ]},
                ])
            texts = [
                processor.apply_chat_template(
                    m,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
                for m in messages_list
            ]

            if "gemma" in processor.__class__.__name__.lower():
                proc_images = [[im] for im in images]
            else:
                proc_images = images
            
            inputs = processor(
                text=texts,
                images=proc_images,
                padding=True,
                return_tensors="pt",
            )
            
            return images,inputs, prompts, gts
    else: 
        example_img = "/g/kreshuk/su/project/qwen_spacial/example/"+ task +"/fly_concat.png"
        example_pil = PIL.Image.open(example_img).convert("RGB")

        def collate(batch):
            images = [b["image"] for b in batch]
            prompts = [b["prompt"] for b in batch]
            gts = [b["gt"] for b in batch]
            messages_list = []
            fixed_images = []
            for im in images:
                if isinstance(im, str):
                    im = PIL.Image.open(im).convert("RGB")
                fixed_images.append(im)

            messages_list = []
            for im, p in zip(fixed_images, prompts):
                messages_list.append([
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": [
                        {"type": "image", "image": example_pil},
                        {"type": "image", "image": im},
                        {"type": "text", "text": p},
                    ]},
                ])
            texts = [
                processor.apply_chat_template(
                    m,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
                for m in messages_list
            ]

            batch_images = []
            for im in fixed_images:
                batch_images.append([example_pil, im])
                
            inputs = processor(
                text=texts,
                images=batch_images,
                padding=True,
                return_tensors="pt",
            )
            
            return images,inputs, prompts, gts
    return collate

def make_collate_fn_noins(processor,example,task):
    def collate(batch):
        images = [b["image"] for b in batch]
        prompts = [b["prompt"] for b in batch]
        gts = [b["gt"] for b in batch]
        messages_list = []
        for im, p in zip(images, prompts):
            messages_list.append([
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im},
                        {"type": "text", "text": p},
                    ],
                },
            ])
        texts = [
            processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True,enable_thinking=False)
            for m in messages_list
        ]

        if "gemma" in processor.__class__.__name__.lower():
            proc_images = [[im] for im in images]
        else:
            proc_images = images
        
        inputs = processor(
            text=texts,
            images=proc_images,
            padding=True,
            return_tensors="pt",
        )
        
        return images,inputs, prompts, gts
    return collate
