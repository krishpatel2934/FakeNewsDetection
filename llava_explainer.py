"""
LLaVA Explainer Module
Generates natural language explanations for fake news predictions

Model: LLaVA-1.5-7B with 4-bit quantization
Purpose: Post-hoc explanation generation
"""
import torch
from transformers import BitsAndBytesConfig, AutoTokenizer
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from PIL import Image
import warnings
warnings.filterwarnings('ignore')


class LLaVAExplainer:
    """LLaVA-based explanation generator"""
    
    def __init__(
        self,
        model_path: str = "liuhaotian/llava-v1.5-7b",
        device: str = "cuda",
        load_4bit: bool = True
    ):
        """Initialize LLaVA explainer"""
        self.device = device
        self.model_path = model_path
        
        print("=" * 80)
        print("INITIALIZING LLaVA EXPLAINER")
        print("=" * 80)
        print(f"\nModel: {model_path}")
        print(f"Device: {device}")
        print(f"Quantization: {'4-bit' if load_4bit else 'FP16'}")
        
        # Load model
        print("\nLoading LLaVA model (downloading ~14GB)...")
        self._load_model(load_4bit)
        
        print("=" * 80)
    
    def _load_model(self, load_4bit):
        """Load LLaVA model"""
        try:
            model_name = get_model_name_from_path(self.model_path)
            
            self.tokenizer, self.model, self.image_processor, self.context_len = load_pretrained_model(
                model_path=self.model_path,
                model_base=None,
                model_name=model_name,
                load_8bit=False,
                load_4bit=load_4bit,
                device_map="auto",
                device=self.device
            )
            
            print("✓ LLaVA loaded successfully")
            
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated(0) / 1024**3
                print(f"✓ GPU memory: {allocated:.2f} GB")
            
        except Exception as e:
            print(f"\n✗ Error: {e}")
            print("\nInstall LLaVA: pip install git+https://github.com/haotian-liu/LLaVA.git")
            raise
    
    def create_prompt(self, text: str, prediction: str, confidence: float) -> str:
        """Create prompt for LLaVA"""
        prompt = f"""A multimodal fake news classifier analyzed this social media post.

Classification: {prediction}
Confidence: {confidence*100:.1f}%

Analyze the image and text to explain why this is {prediction} news.

Text: "{text}"

Provide detailed analysis:"""
        return prompt
    
    def generate_explanation(
        self,
        image: Image.Image,
        text: str,
        prediction: str,
        confidence: float,
        max_new_tokens: int = 512
    ) -> dict:
        """Generate explanation"""
        
        prompt_text = self.create_prompt(text, prediction, confidence)
        
        conv = conv_templates["llava_v1"].copy()
        inp = DEFAULT_IMAGE_TOKEN + '\n' + prompt_text
        conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        
        input_ids = tokenizer_image_token(
            prompt,
            self.tokenizer,
            IMAGE_TOKEN_INDEX,
            return_tensors='pt'
        ).unsqueeze(0).to(self.device)
        
        image_tensor = process_images(
            [image],
            self.image_processor,
            self.model.config
        ).to(self.device, dtype=torch.float16)
        
        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                images=image_tensor,
                image_sizes=[image.size],
                do_sample=True,
                temperature=0.7,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        
        explanation = self.tokenizer.batch_decode(
            output_ids,
            skip_special_tokens=True
        )[0].strip()
        
        return {'explanation': explanation}
    
    def cleanup(self):
        """Free GPU memory"""
        del self.model
        del self.tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("\n✓ LLaVA unloaded")


def test_llava_explainer():
    """Test function"""
    print("\nTesting LLaVA...")
    
    image = Image.new('RGB', (224, 224), color='blue')
    explainer = LLaVAExplainer(load_4bit=True)
    
    result = explainer.generate_explanation(
        image,
        "Breaking news: aliens discovered!",
        "Fake",
        0.85
    )
    
    print("\n" + "=" * 80)
    print("EXPLANATION:")
    print(result['explanation'])
    print("=" * 80)
    
    explainer.cleanup()
    print("\n✓ Test complete!")


if __name__ == "__main__":
    test_llava_explainer()