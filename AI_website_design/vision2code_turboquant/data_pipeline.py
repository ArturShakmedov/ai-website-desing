"""
Synthetic Data Pipeline for Vision-to-Code Model Training

Generates pairs of (screenshot, HTML/CSS code) for training the model.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random
import string
import html
import re
from typing import Dict, List, Tuple, Optional
import json
import base64
from io import BytesIO


class HTMLGenerator:
    """Generates synthetic HTML structures for training data."""
    
    def __init__(self):
        self.html_templates = [
            # Simple card layout
            """
            <div class="container">
              <h1>{title}</h1>
              <div class="card">
                <img src="data:image/svg+xml;base64,{image_data}" alt="Placeholder">
                <h2>{subtitle}</h2>
                <p>{description}</p>
                <button onclick="{button_action}">{button_text}</button>
              </div>
            </div>
            """,
            # Navigation layout
            """
            <nav class="navbar">
              <div class="nav-brand">{brand}</div>
              <ul class="nav-menu">
                <li><a href="{link1_url}">{link1_text}</a></li>
                <li><a href="{link2_url}">{link2_text}</a></li>
                <li><a href="{link3_url}">{link3_text}</a></li>
              </ul>
            </nav>
            <main>
              <section class="hero">
                <h1>{hero_title}</h1>
                <p>{hero_subtitle}</p>
                <button class="cta-button">{cta_text}</button>
              </section>
            </main>
            """,
            # Form layout
            """
            <div class="form-container">
              <h2>{form_title}</h2>
              <form>
                <div class="form-group">
                  <label for="name">Name:</label>
                  <input type="text" id="name" name="name" placeholder="{name_placeholder}">
                </div>
                <div class="form-group">
                  <label for="email">Email:</label>
                  <input type="email" id="email" name="email" placeholder="{email_placeholder}">
                </div>
                <div class="form-group">
                  <label for="message">Message:</label>
                  <textarea id="message" name="message" rows="4" placeholder="{message_placeholder}"></textarea>
                </div>
                <button type="submit">{submit_text}</button>
              </form>
            </div>
            """,
            # Grid layout
            """
            <div class="grid-container">
              <div class="grid-item">
                <h3>{item1_title}</h3>
                <p>{item1_desc}</p>
              </div>
              <div class="grid-item">
                <h3>{item2_title}</h3>
                <p>{item2_desc}</p>
              </div>
              <div class="grid-item">
                <h3>{item3_title}</h3>
                <p>{item3_desc}</p>
              </div>
              <div class="grid-item">
                <h3>{item4_title}</h3>
                <p>{item4_desc}</p>
              </div>
            </div>
            """
        ]
        
        self.css_styles = [
            """
            body {
              font-family: Arial, sans-serif;
              margin: 0;
              padding: 20px;
              background-color: #f5f5f5;
            }
            .container {
              max-width: 800px;
              margin: 0 auto;
              background: white;
              padding: 20px;
              border-radius: 8px;
              box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            h1 {
              color: #333;
              text-align: center;
            }
            .card {
              border: 1px solid #ddd;
              border-radius: 8px;
              padding: 16px;
              margin-top: 16px;
              background: white;
            }
            button {
              background-color: #007bff;
              color: white;
              border: none;
              padding: 10px 20px;
              border-radius: 4px;
              cursor: pointer;
            }
            button:hover {
              background-color: #0056b3;
            }
            """,
            """
            body {
              margin: 0;
              font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }
            .navbar {
              display: flex;
              justify-content: space-between;
              align-items: center;
              padding: 1rem 2rem;
              background-color: #333;
              color: white;
            }
            .nav-menu {
              display: flex;
              list-style: none;
              margin: 0;
              padding: 0;
            }
            .nav-menu li {
              margin-left: 1.5rem;
            }
            .nav-menu a {
              color: white;
              text-decoration: none;
            }
            .hero {
              display: flex;
              flex-direction: column;
              align-items: center;
              justify-content: center;
              text-align: center;
              padding: 4rem 2rem;
              background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
              color: white;
            }
            .cta-button {
              margin-top: 1rem;
              background-color: #fff;
              color: #667eea;
              border: none;
              padding: 0.75rem 1.5rem;
              border-radius: 4px;
              font-size: 1.1rem;
              cursor: pointer;
            }
            """,
            """
            .form-container {
              max-width: 500px;
              margin: 2rem auto;
              padding: 2rem;
              background: white;
              border-radius: 8px;
              box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            }
            .form-group {
              margin-bottom: 1rem;
            }
            label {
              display: block;
              margin-bottom: 0.5rem;
              font-weight: bold;
            }
            input, textarea {
              width: 100%;
              padding: 0.5rem;
              border: 1px solid #ccc;
              border-radius: 4px;
              font-size: 1rem;
            }
            button[type="submit"] {
              width: 100%;
              background-color: #28a745;
              color: white;
              padding: 0.75rem;
              border: none;
              border-radius: 4px;
              font-size: 1.1rem;
              cursor: pointer;
            }
            button[type="submit"]:hover {
              background-color: #218838;
            }
            """
        ]
    
    def generate_random_html(self) -> Tuple[str, str]:
        """Generate a random HTML structure with CSS."""
        # Select random template
        template = random.choice(self.html_templates)
        css = random.choice(self.css_styles)
        
        # Generate random content
        content_vars = {
            'title': self.generate_random_text(3, 6),
            'subtitle': self.generate_random_text(2, 4),
            'description': self.generate_random_text(10, 20),
            'button_text': random.choice(['Click Me', 'Submit', 'Learn More', 'Get Started']),
            'button_action': f"alert('{random.choice(['Hello!', 'Thanks!', 'Success!'])}')",
            'brand': self.generate_random_text(1, 2, capitalize=True),
            'link1_text': random.choice(['Home', 'About', 'Services', 'Contact']),
            'link1_url': f"/{random.choice(['home', 'about', 'services', 'contact'])}",
            'link2_text': random.choice(['Products', 'Blog', 'Pricing', 'FAQ']),
            'link2_url': f"/{random.choice(['products', 'blog', 'pricing', 'faq'])}",
            'link3_text': random.choice(['Careers', 'Support', 'Privacy', 'Terms']),
            'link3_url': f"/{random.choice(['careers', 'support', 'privacy', 'terms'])}",
            'hero_title': self.generate_random_text(3, 6, capitalize=True),
            'hero_subtitle': self.generate_random_text(10, 20),
            'cta_text': random.choice(['Get Started', 'Sign Up', 'Download', 'Join Now']),
            'form_title': random.choice(['Contact Us', 'Sign Up', 'Feedback', 'Get in Touch']),
            'name_placeholder': 'Enter your name',
            'email_placeholder': 'Enter your email',
            'message_placeholder': 'How can we help?',
            'submit_text': 'Submit',
            'item1_title': self.generate_random_text(2, 3, capitalize=True),
            'item1_desc': self.generate_random_text(5, 10),
            'item2_title': self.generate_random_text(2, 3, capitalize=True),
            'item2_desc': self.generate_random_text(5, 10),
            'item3_title': self.generate_random_text(2, 3, capitalize=True),
            'item3_desc': self.generate_random_text(5, 10),
            'item4_title': self.generate_random_text(2, 3, capitalize=True),
            'item4_desc': self.generate_random_text(5, 10),
        }
        
        # Generate base64 image placeholder
        image_data = self.generate_base64_image(200, 150)
        content_vars['image_data'] = image_data
        
        # Format template with content
        html_content = template.format(**content_vars)
        
        # Wrap in full HTML document
        full_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{content_vars['title']}</title>
            <style>{css}</style>
        </head>
        <body>
            {html_content}
        </body>
        </html>
        """
        
        return full_html.strip(), css.strip()
    
    def generate_random_text(self, min_words: int, max_words: int, capitalize: bool = False) -> str:
        """Generate random placeholder text."""
        words = ['lorem', 'ipsum', 'dolor', 'sit', 'amet', 'consectetur', 
                'adipiscing', 'elit', 'sed', 'do', 'eiusmod', 'tempor', 
                'incididunt', 'ut', 'labore', 'et', 'dolore', 'magna', 
                'aliqua', 'enim', 'ad', 'minim', 'veniam', 'quis', 
                'nostrud', 'exercitation', 'ullamco', 'laboris', 'nisi', 
                'aliquip', 'ex', 'ea', 'commodo', 'consequat', 'duis', 
                'aute', 'irure', 'dolor', 'in', 'reprehenderit', 
                'voluptate', 'velit', 'esse', 'cillum', 'dolore', 
                'eu', 'fugiat', 'nulla', 'pariatur', 'excepteur', 
                'sint', 'occaecat', 'cupidatat', 'non', 'proident', 
                'sunt', 'in', 'culpa', 'qui', 'officia', 'deserunt', 
                'mollit', 'anim', 'id', 'est', 'laborum']
        
        num_words = random.randint(min_words, max_words)
        text = ' '.join(random.choices(words, k=num_words))
        
        if capitalize:
            text = text.title()
        
        return text
    
    def generate_base64_image(self, width: int, height: int) -> str:
        """Generate a base64-encoded SVG placeholder image."""
        svg_content = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
          <rect width="{width}" height="{height}" fill="#ddd"/>
          <text x="{width/2}" y="{height/2}" font-family="Arial" font-size="14" fill="#666" text-anchor="middle" dominant-baseline="middle">
            {width}×{height}
          </text>
        </svg>"""
        
        import base64
        encoded = base64.b64encode(svg_content.encode()).decode()
        return encoded


class ScreenshotRenderer:
    """Renders HTML to screenshot images."""
    
    def __init__(self, width: int = 224, height: int = 224):
        self.width = width
        self.height = height
        
        # Check if we can import selenium/webdriver
        try:
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options
            
            chrome_options = Options()
            chrome_options.add_argument("--headless")
            chrome_options.add_argument("--no-sandbox")
            chrome_options.add_argument("--disable-dev-shm-usage")
            chrome_options.add_argument(f"--window-size={width},{height}")
            
            self.driver = webdriver.Chrome(options=chrome_options)
        except ImportError:
            # Fallback to PIL-based renderer
            self.driver = None
            print("Selenium not available. Using PIL fallback renderer.")
    
    def render_html_to_image(self, html_content: str) -> Image.Image:
        """Render HTML to image."""
        if self.driver:
            # Use Selenium to render HTML
            self.driver.get(f"data:text/html;charset=utf-8,{html.escape(html_content)}")
            screenshot = self.driver.get_screenshot_as_png()
            image = Image.open(BytesIO(screenshot))
            return image.convert('RGB').resize((self.width, self.height))
        else:
            # Use PIL fallback - render simple placeholder
            return self.render_placeholder_image()
    
    def render_placeholder_image(self) -> Image.Image:
        """Render a simple placeholder image."""
        image = Image.new('RGB', (self.width, self.height), color='white')
        draw = ImageDraw.Draw(image)
        
        # Draw simple UI elements
        # Header
        draw.rectangle([10, 10, self.width-10, 40], fill='#f0f0f0', outline='#ccc')
        draw.text((20, 20), 'Header Text', fill='black')
        
        # Card
        draw.rectangle([20, 50, self.width-20, 150], fill='#ffffff', outline='#ccc')
        draw.text((30, 60), 'Card Title', fill='black')
        draw.text((30, 80), 'Card content', fill='gray')
        
        # Button
        draw.rectangle([30, 110, 130, 140], fill='#007bff', outline='#0056b3')
        draw.text((50, 118), 'Button', fill='white')
        
        # Footer
        draw.rectangle([10, self.height-30, self.width-10, self.height-10], fill='#f0f0f0', outline='#ccc')
        draw.text((20, self.height-25), 'Footer', fill='black')
        
        return image
    
    def close(self):
        """Close the renderer."""
        if self.driver:
            self.driver.quit()


class CodeTokenizer:
    """Simple tokenizer for HTML/CSS code."""
    
    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.special_tokens = {
            '<PAD>': 0,
            '<SOS>': 1,
            '<EOS>': 2,
            '<UNK>': 3
        }
        
        # Predefined HTML/CSS tokens
        self.html_css_tokens = [
            # HTML tags
            '<html>', '</html>', '<head>', '</head>', '<body>', '</body>',
            '<div>', '</div>', '<span>', '</span>', '<p>', '</p>',
            '<h1>', '</h1>', '<h2>', '</h2>', '<h3>', '</h3>',
            '<a>', '</a>', '<img>', '<br>', '<hr>',
            '<ul>', '</ul>', '<ol>', '</ol>', '<li>', '</li>',
            '<table>', '</table>', '<tr>', '</tr>', '<td>', '</td>', '<th>', '</th>',
            '<form>', '</form>', '<input>', '<button>', '</button>',
            '<script>', '</script>', '<style>', '</style>',
            
            # Attributes
            'class=', 'id=', 'src=', 'href=', 'alt=', 'type=', 'name=', 'value=',
            
            # CSS properties
            'color:', 'background:', 'margin:', 'padding:', 'border:', 'width:', 'height:',
            'display:', 'flex:', 'grid:', 'position:', 'top:', 'left:', 'right:', 'bottom:',
            'font-size:', 'font-family:', 'text-align:', 'align-items:', 'justify-content:',
            
            # Values
            'px', '%', 'em', 'rem', '#fff', '#000', '#f0f0f0', '#007bff', 'none', 'block', 'inline',
            'flex', 'grid', 'relative', 'absolute', 'center', 'left', 'right', 'hidden', 'visible',
            
            # Punctuation and operators
            '{', '}', ';', ':', '.', '#', '[', ']', '(', ')', ',', '&', '|'
        ]
        
        # Build vocabulary
        self.token2idx = self.special_tokens.copy()
        self.idx2token = {v: k for k, v in self.token2idx.items()}
        
        # Add HTML/CSS tokens
        idx = len(self.token2idx)
        for token in self.html_css_tokens:
            if idx < vocab_size:
                self.token2idx[token] = idx
                self.idx2token[idx] = token
                idx += 1
        
        # Fill remaining vocab with characters
        chars = string.ascii_letters + string.digits + string.punctuation + ' \n\t'
        for char in chars:
            if idx < vocab_size and char not in self.token2idx:
                self.token2idx[char] = idx
                self.idx2token[idx] = char
                idx += 1
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        tokens = self.tokenize(text)
        token_ids = []
        
        for token in tokens:
            if token in self.token2idx:
                token_ids.append(self.token2idx[token])
            else:
                # Try character-level tokenization
                for char in token:
                    if char in self.token2idx:
                        token_ids.append(self.token2idx[char])
                    else:
                        token_ids.append(self.special_tokens['<UNK>'])
        
        # Add start and end tokens
        return [self.special_tokens['<SOS>']] + token_ids + [self.special_tokens['<EOS>']]
    
    def tokenize(self, text: str) -> List[str]:
        """Simple tokenization of HTML/CSS text."""
        # This is a simplified tokenizer - in practice you'd want more sophisticated parsing
        tokens = []
        
        # Find and extract HTML tags
        tag_pattern = r'<[^>]+>'
        text_parts = re.split(f'({tag_pattern})', text)
        
        for part in text_parts:
            if not part.strip():
                continue
                
            # If it's a tag, add as single token
            if re.match(tag_pattern, part.strip()):
                tokens.append(part.strip())
            else:
                # Split non-tag text by whitespace and punctuation
                sub_parts = re.findall(r'\w+|[^\w\s]|\s+', part)
                tokens.extend([p for p in sub_parts if p.strip()])
        
        return tokens
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text."""
        tokens = [self.idx2token.get(tid, self.idx2token[self.special_tokens['<UNK>']]) 
                 for tid in token_ids]
        return ''.join(tokens)


class VisionToCodeDataset(Dataset):
    """Dataset for vision-to-code training."""
    
    def __init__(self, size: int = 1000, img_size: int = 224, max_seq_len: int = 512):
        self.size = size
        self.img_size = img_size
        self.max_seq_len = max_seq_len
        
        self.html_generator = HTMLGenerator()
        self.renderer = ScreenshotRenderer(width=img_size, height=img_size)
        self.tokenizer = CodeTokenizer()
        
        # Generate data samples
        self.samples = []
        for _ in tqdm(range(size), desc="Generating dataset"):
            html, css = self.html_generator.generate_random_html()
            image = self.renderer.render_html_to_image(html)
            tokens = self.tokenizer.encode(f"<style>{css}</style>{html}")
            
            # Truncate if too long
            if len(tokens) > max_seq_len:
                tokens = tokens[:max_seq_len]
            
            self.samples.append({
                'image': image,
                'tokens': tokens
            })
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Convert image to tensor
        img_tensor = torch.FloatTensor(np.array(sample['image']).transpose(2, 0, 1)) / 255.0
        
        # Convert tokens to tensor
        tokens_tensor = torch.LongTensor(sample['tokens'])
        
        return {
            'images': img_tensor,
            'targets': tokens_tensor
        }


def create_dataloaders(
    train_size: int = 8000,
    val_size: int = 2000,
    batch_size: int = 2,
    img_size: int = 224,
    max_seq_len: int = 512
) -> Tuple[DataLoader, DataLoader]:
    """Create training and validation dataloaders."""
    train_dataset = VisionToCodeDataset(train_size, img_size, max_seq_len)
    val_dataset = VisionToCodeDataset(val_size, img_size, max_seq_len)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 to avoid multiprocessing issues with image rendering
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, val_loader


# Close the renderer when module is done
import atexit
atexit.register(lambda: ScreenshotRenderer().close() if hasattr(ScreenshotRenderer(), 'close') else None)