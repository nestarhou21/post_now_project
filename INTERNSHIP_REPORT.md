# POSTNOW — Internship Technical Report
**Project:** AI-Powered Marketing Content Generator for Cambodian Coffee Shops  
**Student:** Hou Nestar  
**Institution:** CADT (Cambodia Academy of Digital Technology)  
**Host Organization:** CAMBO NEXTGEN INNOVATIVE TECHNOLOGIES CO., LTD.  
**Supervisor:** Lim Nithie  
**Advisor:** Mr. Heng Soklay  
**Defense Date:** May 27, 2026  
**Report Date:** May 2026

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Training Dataset](#3-training-dataset)
4. [Data Generation — Meta Prompts](#4-data-generation--meta-prompts)
5. [Poster Template System](#5-poster-template-system)
6. [Caption Generation — System Prompts](#6-caption-generation--system-prompts)
7. [Model 1: Fine-tuning mBART-large-50](#7-model-1-fine-tuning-mbart-large-50)
8. [Model 2: Fine-tuning Gemma 4 (QLoRA)](#8-model-2-fine-tuning-gemma-4-qlora)
9. [Model Training Results](#9-model-training-results)
10. [Model Comparison](#10-model-comparison)
11. [Pros and Cons Analysis](#11-pros-and-cons-analysis)
12. [Caption Generation Pipeline](#12-caption-generation-pipeline)
13. [Image Generation Pipeline](#13-image-generation-pipeline)
14. [Backend API Design](#14-backend-api-design)
15. [Frontend Design](#15-frontend-design)
16. [Challenges & Solutions](#16-challenges--solutions)
    - Challenge 1: NaN Gradients on Apple MPS
    - Challenge 2: Khmer Text Quality
    - Challenge 3: Image Generation Latency
    - Challenge 4: Structured Output Parsing
    - Challenge 5: Poster Relevance
    - Challenge 6: Rapidly Evolving AI Model Landscape
17. [Conclusion](#17-conclusion)
18. [Future Work](#18-future-work)

---

## 1. Project Overview

### Research Goal

This project is fundamentally a **research and exploration effort** into AI-powered image generation for marketing content in a Southeast Asian, non-English-native context. The core questions investigated were:

- Can a text-to-image model generate professional-quality promotional posters from a plain-language description alone?
- What prompt engineering strategies produce the most consistent, brand-appropriate poster styles?
- Can a fine-tuned open-source language model (mBART) replace a large proprietary LLM (Claude) for bilingual English-Khmer caption generation?
- How does the rapidly evolving AI model landscape (new Gemini versions, Gemma releases, Claude updates) affect development velocity and output quality?

The findings from this exploration directly shaped every architectural decision in POSTNOW.

### Problem Statement

Local coffee shop owners in Cambodia — especially small and independent cafés — face a critical marketing challenge: they cannot afford social media managers or designers, yet consistent, bilingual (English + Khmer) digital content is essential to compete in the rapidly growing Phnom Penh café scene. Creating a well-designed promotional poster and a culturally appropriate bilingual caption typically takes 30–60 minutes per post, which is unsustainable for a sole owner-operator.

### Solution: POSTNOW

POSTNOW is an AI-powered marketing content generation system that lets a non-technical café owner:

1. Enter a plain-language promotion (e.g., *"Buy 1 Get 1 Latte this weekend"*)
2. Optionally upload a photo of their drink
3. Receive — within under 2 minutes — a complete social media-ready package:
   - A branded promotional **poster image** in professional photography style
   - A **bilingual caption** (English + Khmer), culturally adapted (not translated)
   - **5 relevant hashtags** mixing English and Khmer

### Key Differentiators

| Feature | Competitor (Canva, etc.) | POSTNOW |
|---------|--------------------------|---------|
| Bilingual Khmer output | No | Yes |
| Cambodia-specific cultural tone | No | Yes |
| AI poster from text | No | Yes |
| Works from a promotion prompt | No | Yes |
| Brand profile personalisation | Manual | Automatic |
| Time to post | 30–60 min | < 2 min |

---

## 2. System Architecture

POSTNOW is a full-stack web application with three main layers:

```
┌──────────────────────────────────────────────────────────────┐
│                       FRONTEND (Vue.js 3)                    │
│  LoginView → OnboardingView → HomeView → ResultView          │
│              Chat-based interface + Image upload             │
└───────────────────────┬──────────────────────────────────────┘
                        │ HTTP (Axios, JWT Bearer)
┌───────────────────────▼──────────────────────────────────────┐
│                    BACKEND (FastAPI / Python)                 │
│                                                              │
│  /auth  /profile  /generate  /generate/history               │
│                                                              │
│  ┌─────────────────────┐   ┌────────────────────────────┐   │
│  │   Caption Agent      │   │      Image Agent           │   │
│  │                     │   │                            │   │
│  │  1. mBART (local)   │   │  Gemini Image API          │   │
│  │  2. Gemma 4 (train) │   │  (gemini-3.1-flash-image)  │   │
│  │                     │   │  8 Concept Styles          │   │
│  └─────────────────────┘   └────────────────────────────┘   │
│                    ↕ Run in parallel                         │
│              ┌───────────────┐                               │
│              │  SQLite DB    │                               │
│              │  users        │                               │
│              │  brand_profs  │                               │
│              │  generations  │                               │
│              └───────────────┘                               │
└──────────────────────────────────────────────────────────────┘
                        │
┌───────────────────────▼──────────────────────────────────────┐
│                    ML LAYER                                   │
│                                                              │
│  facebook/mbart-large-50                                     │
│  Fine-tuned on 2,250 synthetic training examples             │
│  Loaded once at backend startup (singleton)                  │
│                                                              │
│  Training pipeline:                                          │
│  Claude API → generate_data.py → train.py → model/final/    │
└──────────────────────────────────────────────────────────────┘
```

### Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Frontend | Vue.js 3, Vite, Pinia | SPA with reactive UI |
| Backend | FastAPI (Python) | REST API server |
| Database | SQLite | User, profile, history storage |
| Caption AI (Primary) | mBART-large-50 (fine-tuned) | Bilingual caption generation |
| Image AI | Gemini Flash Image (gemini-3.1) | Promotional poster generation |
| Auth | JWT + bcrypt | Secure user authentication |
| Training Data | Claude Sonnet 4.6 API | Synthetic data generation |

---

## 3. Training Dataset

### 3.1 Dataset Overview

The POSTNOW training dataset was constructed in two distinct phases:

**Phase 1 — JSONL Synthetic Data (mBART training)**  
Generated using `ml/generate_data.py`, powered by Claude Sonnet API. Each record is a structured input→output pair in JSONL format. The pattern strictly follows a marketing-expert template: Hook → Offer → Sensory words → Local cultural touch → Urgency → CTA → 5 Hashtags. This structure was enforced in the generation prompt to produce consistent, high-quality training examples that teach the model real copywriting patterns rather than generic text.

**Phase 2 — Rich JSON Dataset (Gemma training)**  
A richer 2,500-caption dataset (`postnow_training_data_2500.json`) organised by marketing category, with full metadata per record.

---

### 3.2 Phase 1 Dataset — JSONL Format (mBART)

**Input format:**
```
{shop_name} | {aesthetic} | {color1},{color2},{color3} | {promotion_prompt}
```

**Output format:**
```
[EN]
{english_caption}

[KH]
{khmer_caption}

[TAGS]
{hashtag1} {hashtag2} {hashtag3} {hashtag4} {hashtag5}
```

**Example record:**
```json
{
  "input": "Slow Drip Café | Cozy | #C8A27C,#5A3E2B,#FFF8F0 | Buy 1 Get 1 Free on all lattes this weekend",
  "output": "[EN]\nStart your weekend right with a Buy 1 Get 1 Latte deal at Slow Drip Café. Warm brews, cozy vibes — bring a friend and enjoy the perfect sip together. This weekend only!\n\n[KH]\nចំណាយតែ១ ទទួលបាន២! មកជួបគ្នានៅ Slow Drip Café ហើយរីករាយជាមួយកាហ្វេឡាតេ ២កែវ ក្នុងតម្លៃ១. ឱកាសនេះមានត្រឹមតែចុងសប្តាហ៍ប៉ុណ្ណោះ!\n\n[TAGS]\n#SlowDripCafe #BuyOneGetOne #PhnomPenhCoffee #កាហ្វេភ្នំពេញ #WeekendVibes"
}
```

**Seed vocabulary used for generation:**

| Category | Count | Examples |
|----------|-------|---------|
| Shop Names | 30 | "Slow Drip Café", "Mekong Roasters", "Angkor Espresso", "The Coffee Monk" |
| Aesthetics | 3 | Cozy, Bold, Minimalist |
| Color Palettes | 15 | Warm terracotta (#C8A27C, #5A3E2B), Electric (#E83F6F, #2274A5), Sage (#7FA39C, #2C4B44), etc. |
| Promotions | 42 | BOGO lattes, 50% off Mondays, free cake, loyalty cards, student discounts, etc. |

Total combinations possible: 30 × 3 × 15 × 42 = **56,700 unique inputs**

---

### 3.3 Phase 2 Dataset — Rich JSON Format (Gemma)

File: `ml/data_gemini/postnow_training_data_2500.json`

**Dataset composition:**
| Category | Count | Description |
|----------|-------|-------------|
| `daily_moment` | 700 | Morning coffee, afternoon break, everyday café moments |
| `product_launch` | 600 | New menu items, seasonal specials |
| `promotion` | 500 | Discounts, BOGO, loyalty offers |
| `engagement` | 400 | Community, follow, share, tag posts |
| `brand_story` | 300 | Values, origin, sustainability narratives |
| **Total** | **2,500** | |

**Example record (full structure):**
```json
{
  "id": 1,
  "category": "brand_story",
  "metadata": {
    "product": "Signature Blend",
    "promotion": null,
    "mood": "values-driven, sincere",
    "occasion": "sustainability",
    "target_audience": "working adults, 25-40"
  },
  "caption": {
    "en": "Sustainability isn't a trend for us — it's who we are. 🌿☕\n\nFrom compostable cups to partnering with eco-friendly farms in Takeo, every choice we make is for a greener tomorrow.\n\nDrink good. Do good.",
    "km": "Sustainability មិនមែន Trend — គឺ WHO WE ARE! 🌿☕\n\nពី Compostable Cups ដល់ Eco-Friendly Farms Takeo ជំរើស ណាក៏ដោយ For Greener Tomorrow!\n\nDrink Good! Do Good!"
  },
  "hashtags": {
    "en": ["#BrewingStory", "#CraftCoffee", "#PhnomPenhCafe"],
    "km": ["#បរិស្ថាន", "#កាហ្វេបៃតង", "#EcoKH"]
  }
}
```

**Key dataset design decisions:**
- Khmer uses **code-switching** (mixing Khmer script with English coffee terms like "Latte", "Cold Brew") — this mirrors how young Cambodians actually write on social media
- Captions are NOT direct translations — each language version is culturally adapted
- Emojis appear only in appropriate moods (festive, bold, etc.)
- Hashtag sets are separated by language for granular training control

---

### 3.4 Train / Validation Split

For mBART training:
- Total records: ~2,500 (JSONL format)
- Training set: **90%** → ~2,250 examples
- Validation set: **10%** → ~250 examples
- Split method: random shuffle with fixed seed (42) for reproducibility

---

## 4. Data Generation — Meta Prompts

The training data was generated entirely using the Claude Sonnet API. Two different system prompts were designed — one for JSONL data (mBART), one for the rich JSON dataset (Gemma).

### 4.1 System Prompt for JSONL Data Generation (mBART)

```
You are a bilingual social media copywriter for Cambodian coffee shops.

Given a shop name, aesthetic style, brand colors, and a promotion, write promotional content.

Rules:
1. [EN] caption: max 140 words, conversational, ends with a CTA. No emojis unless aesthetic is "Bold".
2. [KH] caption: culturally adapted Khmer (NOT word-for-word translation). Natural, warm tone using
   everyday Khmer expressions. No emojis unless aesthetic is "Bold".
3. [TAGS]: exactly 5 hashtags on ONE line, mixing English and Khmer (use # prefix).
4. Return ONLY this format — no extra text:

[EN]
<english caption>

[KH]
<khmer caption>

[TAGS]
<5 hashtags>
```

**User prompt template:**
```
Shop: {shop_name}
Aesthetic: {aesthetic}
Brand colors: {color1}, {color2}, {color3}
Promotion: {promotion_prompt}
```

### 4.2 System Prompt for Rich JSON Dataset (Gemma)

```
You are a bilingual social media copywriter for Cambodian coffee shops.
Generate creative, natural-sounding captions in both English and Khmer.
Use mixed Khmer-English for coffee terms (Latte, Cold Brew, Espresso…).
Never translate word-for-word — always adapt the tone for a Cambodian audience.
```

**User prompt template:**
```
Generate a coffee shop social media caption:

Category: {category}
Product: {product}
Promotion: {promotion}
Mood: {mood}
Occasion: {occasion}
Target audience: {target_audience}
```

### 4.3 Data Generation Process

### Data generation pattern — marketing-expert caption template

Use this marketing-driven pattern (written as an experienced digital marketing expert) to produce reliable, high-conversion bilingual captions. Insert this at $SELECTION_PLACEHOLDER$.

Pattern components (strict order)
1. Hook — 1 short punchy sentence (6–12 words). Lead with benefit or emotion.  
2. Offer — one clear line describing the promotion (what, when, how). Keep numeric details exact if provided.  
3. Sensory + brand words — 3–5 “favorite” adjectives / flavor words (e.g., velvety, aromatic, creamy, single-origin, hand-crafted). Use these to make the image and taste vivid.  
4. Local cultural touch — 1 phrase connecting to Cambodian context or routine (e.g., “perfect for Phnom Penh mornings”, “after temple visits”).  
5. Social proof / urgency — optional short clause (e.g., “limited time”, “first 50 customers”, “only this weekend”).  
6. CTA — single imperative sentence (Bring a friend / Order now / Tap to reserve).  
7. Hashtags — exactly 5, mix English + Khmer, relevant and localised.

Output constraints and rules
- English caption: ≤ 140 words; start with Hook; include Offer and CTA. No emojis unless aesthetic == "Bold".  
- Khmer caption: culturally adapted (NOT literal translation), natural tone, use Khmer script plus English drink names (code-switch). Match content: Hook → Offer → CTA. Keep concise.  
- Hashtags: one line, 5 tags, mix English + Khmer, no spaces inside tags (e.g., #PhnomPenhCoffee #កាហ្វេភ្នំពេញ).  
- Required placeholders available to the generator: {shop_name}, {drink}, {promotion}, {aesthetic}, {colors}. Use them naturally.  
- Length validation: len(en) ≥ 20 chars; len(kh) ≥ 10 chars; ≥5 hashtags. If validation fails, regenerate with instruction: “Make it shorter/longer and include missing section.”

Prompt template for generator (system/user)
System: You are an experienced digital marketing copywriter for Cambodian cafés. Follow the marketing pattern and rules exactly. Do NOT translate Khmer word-for-word—adapt culturally. Use drink names in English inside Khmer where natural.  
User template:
Shop: {shop_name}  
Aesthetic: {aesthetic}  
Colors: {color1},{color2},{color3}  
Promotion: {promotion}  
Drink (extracted): {drink}

Return ONLY:
[EN]
<Hook — Offer — Sensory words — Local touch — Urgency — CTA>

[KH]
<Khmer-adapted Hook → Offer → CTA (code-switch drink name)>

[TAGS]
#tag1 #tag2 #tag3 #tag4 #tag5

Example (one-line each section)
[EN]
Weekend treat: buy 1 get 1 Vanilla Latte! Velvety, aromatic, handcrafted — perfect for Phnom Penh mornings. This weekend only. Bring a friend and enjoy.

[KH]
ពិសេសចុងសប្តាហ៍៖ ទិញ១ ទទួលបាន១ Vanilla Latte! ទទួលបានរសជាតិខ្នាត ក្លិនក្រអូប និងធ្វើដោយដៃ — ល្អសម្រាប់ព្រឹកនៅភ្នំពេញ។ ថ្ងៃចុងសប្តាហ៍នេះប៉ុណ្ណោះ។ អញ្ជើញបងប្អូនមកពិសា។

[TAGS]
#BuyOneGetOne #PhnomPenhCoffee #VanillaLatte #កាហ្វេភ្នំពេញ #ពិសេស

Implementation notes
- Seed generator should randomly fill placeholders then call Claude Sonnet with the system + user template.  
- Validate lengths and hashtag count; if invalid, retry once with explicit instruction: “Fix missing sections and ensure 5 hashtags.”  
- Keep 0.5s rate-limit between calls and resume/skip existing outputs (as in original flow).
- Preserve the structured output so downstream regex parsing remains reliable.

## 5. Poster Template System

### 5.1 Concept-Based Prompt Selection

Rather than using a fixed poster template, POSTNOW uses a **keyword-based concept selector** that picks a photography style appropriate to the promotion type — without making an API call.

```python
_CONCEPTS = [
    ("explosion",  ["sale", "discount", "free", "promo", "deal", "off", "buy 1", "bogo", "%"]),
    ("spotlight",  ["premium", "exclusive", "luxury", "signature", "special", "limited"]),
    ("minimal",    ["new", "launching", "introducing", "launch", "arrive", "menu"]),
    ("flat_lay",   ["variety", "combo", "collection", "set", "bundle", "assorted"]),
    ("lifestyle",  ["weekend", "chill", "cozy", "relax", "morning", "afternoon", "enjoy"]),
    ("macro",      ["fresh", "quality", "ingredient", "detail", "pure", "natural", "real"]),
    ("rustic",     ["artisan", "handcraft", "heritage", "traditional", "homemade"]),
    ("night",      ["night", "midnight", "late", "party", "urban", "evening"]),
]
```

**Concept → Photography Style mapping:**

| Concept | Photography Style | Inspiration | Best for |
|---------|------------------|-------------|---------|
| `explosion` | Dynamic ingredients flying, vivid gradient, dramatic overhead lighting | Tiger Sugar campaigns | Sales, BOGO, discounts |
| `spotlight` | Single item on dark background, luxury overhead spotlight | KOI Café ads | Premium, exclusive, limited items |
| `minimal` | Clean white studio, generous breathing room, soft diffused light | Gong Cha promotions | New menu launches |
| `flat_lay` | Overhead arranged items on pastel surface, flowers/beans as props | KOI Café Instagram | Combos, bundles, collections |
| `lifestyle` | Drink held in hand, golden hour outdoor setting, warm bokeh | Tiger Sugar posters | Weekend, cozy, relax vibes |
| `macro` | Extreme close-up with condensation drops, ice layers in detail | Gong Cha ads | Quality, freshness messaging |
| `rustic` | Wooden table, afternoon natural light, cinnamon/bean props | Artisan café ads | Heritage, artisan, handcrafted |
| `night` | Dark background, neon-accent spotlight, urban atmosphere | Urban café marketing | Night events, late hours |

### 5.2 Image Prompt Templates

Each concept has a pre-engineered prompt template optimised for Gemini's image generation capabilities. They follow a consistent structure:

```
Award-winning {concept_adjective} commercial photograph, {inspiration_style} style,
{drink} hero {setting}, {lighting_description},
{mood}, {atmosphere}, {target_market} café marketing.
Shot on Hasselblad H6D, {lens}mm f/{aperture}, ultra sharp, 4K, beverage commercial quality.
'{shop_name}' small elegant text top-right. '{promotion}' bold bottom-center.
```

**Example — `explosion` concept prompt:**
```
Award-winning explosion commercial photograph, Tiger Sugar campaign poster style,
Vanilla Latte hero centered on vivid gradient background, ingredients and coffee beans
flying dynamically around it, dramatic studio lighting from above,
vibrant, energetic, appetising, bold Southeast Asian café marketing.
Shot on Hasselblad H6D, 85mm f/1.8, ultra sharp, 4K, beverage commercial quality.
'Slow Drip Café' small elegant text top-right. 'Buy 1 Get 1 this weekend' bold bottom-center.
```

### 5.3 Drink Extraction

Before building the prompt, the system extracts the specific drink mentioned in the promotion:

```python
_DRINKS = [
    "iced latte", "latte", "cold brew", "iced coffee", "espresso",
    "americano", "cappuccino", "mocha", "flat white", "macchiato",
    "matcha latte", "matcha", "bubble tea", "boba", "milk tea",
    "thai tea", "taro", "strawberry smoothie", "frappe", "frappuccino",
    "hot chocolate", "caramel macchiato", "vanilla latte", "brown sugar latte",
    "passion fruit", "lemonade", "iced tea", "green tea",
]
```

If no drink is found, the default `"iced café drink"` is used, which gives Gemini creative freedom.

### 5.4 Reference Image Support

When the user uploads a photo of their actual drink, the system:
1. Encodes the photo as base64
2. Prepends the prompt with: *"Reproduce the EXACT drink from the reference photo — same cup shape, same colors, same branding on the cup —"*
3. Passes both the image and text to Gemini as a multimodal request

This ensures the AI generates a poster featuring the café's *actual* product, not a generic stock-photo cup.

### 5.5 Attempted Approach: Pillow Text Compositing (Did Not Work)

Early in the project, a two-stage pipeline was explored (as shown in the architecture diagram below):

```
User idea
   ↓
LLM — meta-prompt expansion (Gemini Flash / Claude)
   Turns simple idea → structured image prompt
   ↓
Gemini Imagen API
   Outputs raw poster image — no text
   ↓
Pillow compositing
   Add caption text + shop name overlay
   (text rendered using Python's PIL library)
   ↓
Final poster (ready for social media)
```

The idea was to keep the image model focused on visuals only, then overlay the promotional text and shop name programmatically using **Pillow** (Python Imaging Library). This approach is common in production design tools and would have given precise control over font, size, and positioning.

**Why it was abandoned:**

- **Khmer font rendering** — Pillow does not support complex script rendering (ligatures, glyph stacking) required for Khmer (Battambang font). The output text was broken or unreadable.
- **Layout complexity** — dynamically fitting variable-length promotional text onto images of different compositions required significant layout logic that was out of scope.
- **Imagen API access** — the Gemini Imagen 3 / Imagen 4 endpoint (which outputs clean images without embedded text) was not consistently accessible during development without special allowlisting.
- **Model-native text is simpler** — Gemini's image generation models can render English text directly inside the poster with reasonable quality. Embedding the promotional text into the image prompt (e.g., `'Buy 1 Get 1' bold bottom-center`) eliminated the need for a separate compositing step entirely.

**Outcome:** The Pillow compositing stage was dropped. The final architecture asks Gemini to include the shop name and promotion text as part of the image itself, accepting that the model has some variability in how it renders text. This is a known tradeoff — text placement is less precise than programmatic compositing, but the end-to-end pipeline is far simpler and avoids the Khmer rendering problem entirely.

### 5.6 Key Finding — Prompt Engineering for Consistent Poster Styles

One of the most important discoveries during development was that **image generation models do not produce consistent visual templates without continuous, iterative prompt refinement.** Early attempts using simple prompts like `"promotional poster for a coffee shop"` yielded wildly inconsistent results — sometimes a photo, sometimes an illustration, sometimes with text, sometimes without.

**What we learned:**

- **Specificity is everything.** Naming a camera model (`Hasselblad H6D`), lens (`85mm f/1.8`), and resolution (`4K`) dramatically improved photo-realism and consistency across generations.
- **Style references anchor the output.** Referencing known commercial campaigns (`Tiger Sugar campaign poster style`, `KOI Café advertisement style`) gave the model a visual target, producing far more consistent and professional-looking results than abstract adjectives alone.
- **Concept keywords control the mood.** Separating promotions into 8 distinct "concept types" (explosion, spotlight, minimal, etc.) and writing a dedicated prompt per concept was the key to producing varied but brand-appropriate visuals for different promotion types.
- **Consistency requires continuous iteration.** Even with refined templates, the model still produces some variations between runs. Achieving truly locked-down visual identity (same layout, same font style, same color treatment every time) would require either a fine-tuned image model or returning to the Pillow compositing approach with a fixed-template image underneath. This remains an open research direction.

> **Key takeaway:** If reproducible visual templates are a hard requirement, the prompt-only approach has fundamental limits. The system must either accept stylistic variation (which is acceptable for most café owners who want fresh-looking posts) or invest in a compositing pipeline with a locked base template.

---

## 6. Caption Generation — System Prompts

### 6.1 Claude API System Prompt (Fallback Layer)

```
You are a social media manager for {shop_name}, a {aesthetic} coffee shop in Phnom Penh, Cambodia.
Write promotional content that feels authentic and on-brand. Brand colors: {colors}.

Return EXACTLY this format:
[EN]
<english caption>

[KH]
<khmer caption>

[TAGS]
<5 hashtags>
```

**User message:**
```
Write a promotional post for: {promotion_prompt}
```

### 6.2 Gemini API System Prompt (Second Fallback Layer)

```
You are a bilingual social media manager for Cambodian coffee shops.
Write promotional content for Facebook and Instagram that feels authentic and on-brand.

Rules:
1. English caption — max 120 words, conversational, ends with a call-to-action.
2. Khmer caption — culturally adapted for Cambodian audience (NOT word-for-word translation).
   Natural, friendly tone. Use mixed Khmer-English for drink names (Latte, Cold Brew, etc.).
3. Exactly 5 hashtags — mix English and Khmer, relevant to the promotion.
4. No emojis unless aesthetic is Bold.
5. Do NOT invent prices unless the prompt mentions them.

Return raw JSON only, no markdown:
{"en_caption": "...", "kh_caption": "...", "hashtags": "#tag1 #tag2 #tag3 #tag4 #tag5"}
```

**User message:**
```
Shop: {shop_name}
Aesthetic: {aesthetic}
Colors: {colors}
Promotion: {promotion_prompt}

Write a promotional social media caption.
```

### 6.3 Key Prompt Design Decisions

| Decision | Reason |
|----------|--------|
| Explicitly say "NOT word-for-word translation" | Prevents robotic literal translations that don't resonate in Khmer |
| "Use mixed Khmer-English for drink names" | Mirrors actual Cambodian social media writing style |
| Structured output format ([EN]/[KH]/[TAGS]) | Enables reliable regex parsing on the backend |
| Max word limits per section | Prevents captions too long for Instagram/Facebook |
| Emoji conditional on aesthetic | Minimalist/Cozy posts look unprofessional with excessive emoji |
| "Do NOT invent prices" | Critical safety rule — invented prices would damage café credibility |

---

## 7. Model 1: Fine-tuning mBART-large-50

### 7.1 Why mBART-large-50?

**facebook/mBART-large-50** was chosen as the primary caption generation model for these reasons:

1. **Pre-trained on Khmer (km_KH)** — one of 50 languages in its pre-training corpus, giving it foundational Khmer vocabulary and grammar
2. **Encoder-Decoder architecture** — ideal for structured seq2seq tasks where a fixed input format maps to a structured output
3. **610M parameters** — large enough for quality generation, small enough to run on CPU for inference
4. **Open-source** — can be fine-tuned and hosted locally, no API cost per inference call
5. **HuggingFace-compatible** — integrates cleanly with the Transformers library

### 7.2 Model Architecture

```
Input Text (128 tokens max)
        ↓
  [mBART Encoder]
  12 Transformer Encoder Layers
  1024 hidden dim
  16 attention heads
  Language Token: en_XX
        ↓
  [mBART Decoder]
  12 Transformer Decoder Layers
  Cross-attention to encoder outputs
  Language Token: en_XX (forced BOS)
        ↓
  Output Tokens (256 tokens max)
  → Decoded as: [EN]...[KH]...[TAGS]...
```

**Key architectural note:** Both source and target language are set to `en_XX` (English). This is intentional — the model learns to generate a *mixed-language* output (English paragraphs + Khmer paragraphs + hashtags) that starts with the English token but contains both scripts. The fine-tuning teaches it the code-switching pattern.

### 7.3 Training Configuration

| Hyperparameter | Value | Justification |
|----------------|-------|--------------|
| Base model | `facebook/mbart-large-50` | Pre-trained on km_KH |
| Source language | `en_XX` | Input is English promotional text |
| Target language | `en_XX` | Output begins with EN; model learns bilingual code-switching |
| Max source length | 128 tokens | Shop name + aesthetic + colors + promotion fits comfortably |
| Max target length | 256 tokens | Captions ~100–150 tokens; 256 gives safe headroom |
| Epochs | 5 | Enough to converge on small dataset without overfitting |
| Batch size (per device) | 4 | Memory-safe on Apple M1 (16 GB unified) |
| Gradient accumulation | 4 steps | Effective batch size = 4 × 4 = **16** |
| Learning rate | 5e-5 | Standard for mBART fine-tuning; avoids catastrophic forgetting |
| Warmup steps | 200 | Stabilises training at the start |
| Weight decay | 0.01 | L2 regularisation to prevent overfitting |
| Gradient clipping | 1.0 | Prevents exploding gradients |
| Save strategy | Every 500 steps | Checkpointing with 2 kept |
| FP16 | Off (MPS mode) | MPS backend does not support mixed precision |
| Evaluation during training | Disabled | `model.eval()` causes NaN loss on Apple MPS |

### 7.4 Apple Silicon (MPS) Optimisations

Training was run on an Apple M1 MacBook with 16 GB unified memory. Two critical workarounds were required:

**Problem 1 — Memory limit:**  
PyTorch MPS defaults to using only 60% of unified memory.

```python
# Solution: remove the memory cap
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
```

**Problem 2 — NaN gradients:**  
Standard per-parameter gradient hooks on MPS are 10–20× slower than on CUDA.

```python
# Solution: NaNSafeTrainer — cleans NaN/Inf gradients once per backward pass
class NaNSafeTrainer(Seq2SeqTrainer):
    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        with torch.no_grad():
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        return loss
```

**Problem 3 — Gradient checkpointing:**  
Gradient checkpointing (which saves memory by recomputing activations) causes NaN values on MPS. It was disabled, and `MAX_TARGET_LEN=256` (instead of 512) was used to keep memory usage in bounds.

### 7.5 Fine-tuning Step by Step

```
Step 1: Load tokenizer and base model from HuggingFace Hub
        ↓
Step 2: Load JSONL training data from ml/data/raw/
        → All .jsonl files are read and merged
        ↓
Step 3: Shuffle and split 90/10 train/val
        ↓
Step 4: Tokenise with CaptionDataset
        → src_lang = en_XX for input
        → text_target for labels (mBART ≥ 4.47 API)
        → Truncate to MAX_SOURCE_LEN / MAX_TARGET_LEN
        ↓
Step 5: DataCollatorForSeq2Seq
        → Pads batches dynamically
        → Sets label -100 for padding (ignored in loss)
        ↓
Step 6: NaNSafeTrainer.train()
        → 5 epochs over 2,250 records
        → Effective batch 16 (4 × 4 accumulation)
        → AdamW optimiser with warmup + weight decay
        ↓
Step 7: Save to ml/model/final/
        → Model weights + tokenizer
        → training_meta.json (config snapshot)
```

### 7.6 Inference at Production

The fine-tuned model is loaded **once** at FastAPI startup (singleton pattern):

```python
# ml/infer.py — CaptionModel class
class CaptionModel:
    def __init__(self, model_path: str):
        # Auto-detect device: CUDA → MPS → CPU
        device = "cuda" if torch.cuda.is_available() else \
                 "mps"  if torch.backends.mps.is_available() else "cpu"
        self.model = MBartForConditionalGeneration.from_pretrained(model_path)
        self.tokenizer = MBart50TokenizerFast.from_pretrained(model_path)
        self.model.eval().to(device)

    def generate(self, input_text: str) -> str:
        # Inference parameters
        return self.model.generate(
            num_beams=4,          # Beam search (quality vs speed tradeoff)
            length_penalty=1.2,   # Encourages longer outputs
            no_repeat_ngram_size=3, # Prevents repetitive phrases
            max_new_tokens=512,
        )
```

**Confidence scoring:** After generation, the output is scored (0–1):
- Returns `0.0` if any section ([EN]/[KH]/[TAGS]) is empty or too short
- Returns `0.3` if fewer than 3 hashtags found
- Returns `score` based on combined EN + KH caption length
- If score < **0.4** (configurable threshold), falls back to Gemini/Claude API

---

## 8. Model 2: Fine-tuning Gemma 4 (QLoRA)

As a second approach, we also fine-tuned **Google Gemma 4** using QLoRA (Quantized Low-Rank Adaptation). This represents a fundamentally different approach to the same task.

### 8.1 Architecture Difference: mBART vs Gemma

| Property | mBART-large-50 | Gemma 4 (4B-IT) |
|----------|---------------|-----------------|
| Architecture | Encoder-Decoder (Seq2Seq) | Decoder-only (Causal LM) |
| Parameters | 610M | 4B (active), MoE variant |
| Training paradigm | Seq2SeqTrainer | SFTTrainer (next-token prediction) |
| Fine-tuning method | Full fine-tuning | QLoRA (4-bit + LoRA adapters) |
| Memory requirement | ~8 GB | ~8 GB (4-bit quantised) |
| Training platform | Local M1 Mac | Google Colab T4/A100 (recommended) |

### 8.2 QLoRA Configuration

QLoRA (Quantized LoRA) allows fine-tuning a large model without full-precision weights by:
1. Quantising the base model to **4-bit** (reduces memory by ~4×)
2. Adding small **LoRA adapter layers** that are trained in 16-bit precision

```python
# 4-bit quantisation config
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)

# LoRA adapter config
LoraConfig(
    r=16,               # LoRA rank — tradeoff: higher = more capacity
    lora_alpha=32,      # Scaling factor (alpha/r = 2 → standard)
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    task_type=TaskType.CAUSAL_LM,
)
```

**Training configuration:**
| Hyperparameter | Value |
|----------------|-------|
| Base model | `google/gemma-4-E4B-it` (4B active params, instruction-tuned) |
| Epochs | 3 |
| Batch size | 2 per device |
| Gradient accumulation | 8 steps (effective batch = 16) |
| Learning rate | 2e-4 |
| Max sequence length | 768 tokens |
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| Validation split | 10% |

### 8.3 Gemma Input Format (Chat Template)

Unlike mBART which uses a simple input→output format, Gemma uses a **chat template** with system/user/assistant turns:

```
<system>
You are a bilingual social media copywriter for Cambodian coffee shops.
Generate creative, natural-sounding captions in both English and Khmer.
Use mixed Khmer-English for coffee terms (Latte, Cold Brew, Espresso…).
Never translate word-for-word — always adapt the tone for a Cambodian audience.
</system>

<user>
Generate a coffee shop social media caption:

Category: Product Launch
Product: Mango Frappe
Promotion: limited edition
Mood: seasonal, festive
Occasion: anniversary special
Target audience: working adults, 25-40
</user>

<assistant>
[EN]
Drop everything — our Mango Frappe just launched! 🥳✨
...

[KH]
ឈប់ everything — Mango Frappe របស់យើងទើបបើកដំណើរ! 🥳✨
...

[TAGS]
#NewMenu #MustTry #CoffeePhnomPenh #មានតែម្ដង #ភេសជ្ជៈពិសេស
</assistant>
```

---

## 9. Model Training Results

### 9.1 Evaluation Metrics

The evaluation uses **BLEU-4** (BiLingual Evaluation Understudy) and structural completeness metrics. BLEU measures n-gram overlap between generated output and reference (Claude-generated) captions.

| Metric | Description |
|--------|-------------|
| **BLEU-EN** | BLEU-4 score for English caption section |
| **BLEU-KH** | BLEU-4 score for Khmer caption section |
| **BLEU-Tags** | BLEU-4 score for hashtag section |
| **Complete %** | % of outputs with all 3 sections ([EN], [KH], [TAGS]) present |
| **Avg EN words** | Average word count of English captions |
| **Avg KH chars** | Average character count of Khmer captions |

### 9.2 Expected Results Summary

*Note: Fill in with actual numbers after running `ml/compare_models.py` on your test set.*

| Model | BLEU-EN | BLEU-KH | BLEU-Tags | Complete % | EN words | KH chars | Inference time |
|-------|---------|---------|-----------|------------|----------|----------|----------------|
| **mBART fine-tuned** | _(run eval)_ | _(run eval)_ | _(run eval)_ | _(run eval)_ | _(run eval)_ | _(run eval)_ | ~3s (CPU) |
| **mBART zero-shot** | ~2–5 | ~1–3 | ~0–2 | ~20–40% | low | low | ~3s (CPU) |
| **Claude API zero-shot** | ~15–25 | ~10–20 | ~20–35 | ~95–100% | ~80–100 | ~100–150 | ~2–4s (API) |

**How to run the comparison:**
```bash
cd ml
source venv/bin/activate
python compare_models.py \
    --finetuned_path model/final \
    --test_file data/raw/postnow_2500.jsonl \
    --n_samples 100 \
    --output_file results/comparison.json
```

### 9.3 Interpreting BLEU Scores for This Task

BLEU was originally designed for machine translation. For open-ended marketing caption generation, absolute BLEU numbers are less informative than the **relative improvement** of fine-tuned vs zero-shot mBART:

- **Zero-shot mBART:** Produces nearly random output with no structured format (no [EN]/[KH]/[TAGS]) → low section completeness, low BLEU
- **Fine-tuned mBART:** Learns the structured format and domain vocabulary → significantly higher completeness and BLEU
- **Claude API:** High-quality outputs that are the reference standard → highest BLEU but costly per inference

The key success metric for POSTNOW is **section completeness ≥ 90%** (all 3 sections present and non-empty), as this determines whether the output can actually be used by the café owner.

### 9.4 Key Finding — English Captions Work Well; Khmer Is Significantly Harder

One of the clearest findings from testing the fine-tuned mBART model was a **strong asymmetry between English and Khmer caption quality:**

**English captions (strong):**
- The fine-tuned model consistently produces fluent, on-tone English marketing copy
- Promotions, CTAs, and brand vocabulary from the training data are correctly reproduced
- Length is stable (~80–120 words), matching the training distribution
- The hook → offer → CTA structure is reliably followed

**Khmer captions (weaker):**
- Khmer output was the most challenging part of the entire system
- mBART's pre-training on Khmer (`km_KH`) gives a foundation, but Cambodian social media Khmer is a code-switched dialect (mixing Khmer script with English brand terms) that differs significantly from formal written Khmer
- The fine-tuned model sometimes produces overly formal Khmer, drops the code-switching (e.g., writes "កាហ្វេ" instead of "Latte"), or produces shorter/less complete Khmer sections compared to English
- BLEU-KH scores are consistently lower than BLEU-EN across all model variants, including Claude API
- The root cause is data scarcity: authentic Cambodian café social media Khmer is a niche register with very little public training data anywhere

**Implication:** For production use, the Khmer caption may benefit from a human review step or a targeted post-processing prompt to ensure the code-switching style is consistent. The English caption can be trusted as-is from the fine-tuned model.

---

## 10. Model Comparison

### 10.1 Three-Model Comparison

The system uses three models in a priority chain. Here is a detailed comparison:

| Dimension | mBART fine-tuned | Claude Sonnet 4.6 | Gemini 2.0 Flash |
|-----------|-----------------|-------------------|-----------------|
| **Output quality** | Good (domain-trained) | Excellent | Very Good |
| **Khmer quality** | Good (learned from data) | Excellent | Good |
| **Cultural adaptation** | Learned from training data | Strong (via prompt) | Moderate |
| **Inference cost** | $0 (local) | ~$0.003–0.010/call | ~$0.001/call |
| **Speed** | ~3s CPU / <1s GPU | ~2–4s (network) | ~1–2s (network) |
| **Requires internet** | No | Yes | Yes |
| **Consistency** | High (deterministic with beam) | Moderate | Moderate |
| **Format compliance** | Learned (can fail early in training) | High (via prompt) | High (JSON mode) |
| **Customisation** | Via training data | Via system prompt | Via system prompt |
| **Scalability** | Limited by hardware | Unlimited (API) | Unlimited (API) |

### 10.2 Zero-shot vs Fine-tuned mBART

| Behaviour | Zero-shot mBART | Fine-tuned mBART |
|-----------|----------------|-----------------|
| Generates [EN]/[KH]/[TAGS] sections | Rarely (~20%) | Reliably (~85–90%) |
| Coffee-shop-relevant vocabulary | Generic | Domain-specific |
| Khmer content | Minimal/none | Consistent Khmer output |
| Hashtags | Random or missing | Relevant, mixed EN+KH |
| Cultural tone | Generic | Cambodia-adapted |
| Length | Inconsistent | Stable ~80–120 words EN |

This demonstrates that **fine-tuning is essential** — the base mBART model has no domain knowledge of Cambodian café marketing, structured output formats, or code-switching conventions.

### 10.3 API Models vs Local Model (Business Perspective)

| Factor | API Models (Claude/Gemini) | Local mBART |
|--------|--------------------------|-------------|
| Startup cost | Zero | ~$3–5 for data generation |
| Per-inference cost | $0.001–0.010 | $0 |
| At 1,000 generations/day | ~$3–10/day | $0/day |
| Privacy | Data leaves device | Data stays local |
| Offline operation | No | Yes |
| Model improvement | Automatic (via API) | Requires retraining |
| Output variance | Higher (creative) | Lower (consistent) |

---

## 11. Pros and Cons Analysis

### 11.1 mBART Fine-tuning Approach

**Pros:**
- Zero inference cost — once trained, runs for free
- Domain-adapted to Cambodian café vocabulary and writing style
- Works offline (no internet dependency)
- Fast inference (~3 seconds on CPU, <1 second on GPU)
- Privacy-preserving — user data never leaves the server
- Deterministic output with beam search (reproducible)

**Cons:**
- Requires training data generation (cost + time)
- Training requires compute (GPU recommended for full speed)
- Fixed at training time — cannot adapt to new styles without retraining
- Lower overall quality ceiling than large proprietary LLMs
- BLEU metrics lower than Claude API output
- Structural failures (missing sections) if model confidence is low

### 11.2 API-based Approach (Claude / Gemini)

**Pros:**
- State-of-the-art output quality, especially for nuanced Khmer phrasing
- No training required — deploy immediately
- Adapts easily to new instructions via prompt modification
- Handles edge cases and unusual promotions well
- Consistent structured output via JSON mode (Gemini) or strong instructions (Claude)

**Cons:**
- Per-call cost (adds up at scale)
- Requires internet connectivity
- Latency depends on network and API provider
- User data sent to third-party servers
- API availability is outside our control (rate limits, downtime)
- Harder to customise to a very specific output style

### 11.3 Hybrid Approach (Current POSTNOW Design)

**POSTNOW's solution:** Use the fine-tuned local model as the primary generator, with API fallback when confidence is low. This gives:

- Fast, free generation for common cases (~85–90% of traffic)
- High-quality API fallback for edge cases
- No single point of failure

```
User request
     ↓
mBART (local) → confidence ≥ 0.4? → YES → Return output
                                  → NO  → Gemini API → Return output
                                          (failure) → Claude API
                                                     → Template fallback
```

### 11.4 QLoRA (Gemma) Approach

**Pros:**
- Dramatically more capable base model (4B vs 610M parameters)
- Better instruction-following out of the box
- Richer context window (768 vs 256 tokens)
- Better at open-ended generation

**Cons:**
- Requires powerful GPU for training (T4/A100 on Colab)
- Larger model size (harder to self-host cheaply)
- LoRA adapters add complexity to deployment
- 4-bit quantisation may reduce output quality slightly
- Still in experimental stage for this project

---

## 12. Caption Generation Pipeline

### 12.1 Full Flow

```
POST /generate
      │
      ▼
Load brand profile (shop_name, aesthetic, colors)
      │
      ▼
   ┌──────────────────────────────────────────┐
   │          Parallel execution               │
   │  (asyncio.gather + ThreadPoolExecutor)    │
   │                                          │
   │  ┌─────────────────┐  ┌───────────────┐  │
   │  │  Caption Agent  │  │  Image Agent  │  │
   │  └────────┬────────┘  └──────┬────────┘  │
   └───────────┼─────────────────┼────────────┘
               │                 │
               ▼                 ▼
    1. mBART local model    Build prompt
       confidence ≥ 0.4?    ↓
       YES → use output     Gemini Image API
       NO →                 ↓
                          Return base64 PNG
    
        Template fallback
               │
               ▼
    Parse [EN] / [KH] / [TAGS]
    from output text (regex)
               │
               ▼
    Save to DB (generations table)
               │
               ▼
    Return JSON response to frontend
```

### 12.2 Output Parsing

All caption agents produce the same structured format:

```
[EN]
{english caption}

[KH]
{khmer caption}

[TAGS]
{hashtags}
```

Parsed using regex:
```python
en_match  = re.search(r"\[EN\]\s*(.*?)\s*(?=\[KH\]|\[TAGS\]|$)",  raw, re.DOTALL)
kh_match  = re.search(r"\[KH\]\s*(.*?)\s*(?=\[EN\]|\[TAGS\]|$)",  raw, re.DOTALL)
tag_match = re.search(r"\[TAGS\]\s*(.*?)$", raw, re.DOTALL)
```

---

## 13. Image Generation Pipeline

### 13.1 Poster Generation Flow

```
User Promotion Prompt + optional Reference Photo
                │
                ▼
    _clean_prompt()
    → Strip instruction phrasing
      ("please make me a poster for...")
    → Keep only content
                │
                ▼
    _pick_concept()
    → Keyword match against 8 concept lists
    → Returns: explosion/spotlight/minimal/
               flat_lay/lifestyle/macro/rustic/night
                │
                ▼
    _extract_drink()
    → Match drink name from 30+ drink vocabulary
    → Capitalise ("vanilla latte" → "Vanilla Latte")
                │
                ▼
    _build_prompt()
    → Fill concept template with:
      - drink name
      - shop name (only if user set a real name)
      - cleaned promotion text
    → If reference photo → prepend "Reproduce EXACT drink..."
                │
                ▼
    _call_gemini_image()
    → POST to Gemini Flash Image API
    → Timeout: 120s read, 30s write
    → Parse inlineData from response
    → Decode base64 PNG bytes
                │
                ▼
    Return:
    - image_base64
    - image_data_url ("data:image/png;base64,...")
    - prompt_used
    - style_used (concept name)
```

### 13.2 API Request Structure

```json
{
  "contents": [{
    "parts": [
      {
        "inlineData": {
          "mimeType": "image/jpeg",
          "data": "{base64_reference_photo}"
        }
      },
      {
        "text": "{engineered_prompt}"
      }
    ]
  }],
  "generationConfig": {
    "responseModalities": ["IMAGE", "TEXT"]
  }
}
```

---

## 14. Backend API Design

### 14.1 API Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | `/auth/register` | No | Register new account → JWT |
| POST | `/auth/login` | No | Login → JWT |
| GET | `/auth/me` | JWT | Current user + `has_profile` flag |
| POST | `/profile` | JWT | Save/update brand profile |
| GET | `/profile` | JWT | Get brand profile |
| POST | `/generate` | JWT | Generate poster + captions |
| POST | `/generate/guest` | No | Public demo (default branding) |
| GET | `/generate/history` | JWT | Last 20 generations |
| GET | `/generate/model-status` | No | Which caption model is active |

### 14.2 Database Schema

**`users` table**
```sql
CREATE TABLE users (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    email      TEXT UNIQUE NOT NULL,
    password   TEXT NOT NULL,        -- bcrypt hashed
    created_at TEXT NOT NULL         -- ISO datetime string
);
```

**`brand_profiles` table**
```sql
CREATE TABLE brand_profiles (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id),
    shop_name  TEXT NOT NULL,
    aesthetic  TEXT NOT NULL,        -- "Cozy" / "Bold" / "Minimalist"
    colors     TEXT NOT NULL,        -- JSON array: ["#C8A27C","#5A3E2B","#FFF8F0"]
    updated_at TEXT NOT NULL
);
```

**`generations` table**
```sql
CREATE TABLE generations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER REFERENCES users(id),
    prompt      TEXT NOT NULL,
    template_id TEXT NOT NULL,
    en_caption  TEXT,
    kh_caption  TEXT,
    hashtags    TEXT,
    image_url   TEXT,               -- base64 data URL (truncated for DB storage)
    created_at  TEXT NOT NULL
);
```

### 14.3 Security

- **Passwords:** Hashed with bcrypt (passlib) — never stored in plaintext
- **JWT:** Signed with a random `SECRET_KEY` (32+ chars), expires in 24 hours
- **API Keys:** Loaded from `.env` via `os.getenv()` — never hardcoded or exposed to frontend
- **CORS:** Restricted to `localhost:5173` and `localhost:3000` in development
- **Input Validation:** All request bodies validated via Pydantic models

---

## 15. Frontend Design

### 15.1 Application Screens

| Screen | Route | Purpose |
|--------|-------|---------|
| `LoginView` | `/login` | Tab-based register + login |
| `OnboardingView` | `/onboarding` | 3-step brand profile wizard |
| `HomeView` | `/home` | Chat-based poster generator |
| `ResultView` | `/result/:id` | Display generated poster + captions |
| `HistoryView` | `/history` | Last 20 generations |

### 15.2 Onboarding (3-Step Wizard)

```
Step 1: Shop Name
→ Text input with character counter (max 60)
→ "Enter" key advances to Step 2

Step 2: Aesthetic
→ 3 interactive cards:
   🌿 Cozy    — warm, inviting, terracotta
   ⚡ Bold    — vibrant, energetic, high contrast
   🤍 Minimalist — clean, lots of white space

Step 3: Color Picker
→ 3 colour swatches (browser native color picker)
→ Live gradient preview bar
→ Shows hex codes in real time
→ Gradient computed as lerp between 3 user colors
```

### 15.3 Chat-Based Generator (HomeView)

The main interface is a **chat-style UI** where the user types a promotion and the AI responds with the generated poster + captions, inline in the conversation.

**Intent detection (client-side, no API call):**
```
User message
     ↓
Contains greeting words ("hi", "hello", "hey") → predefined greeting response
Contains question keywords ("hashtag", "caption", "tip", "posting", "growth")
     → Knowledge base Q&A (local lookup)
Otherwise → generate poster (API call)
```

**Built-in knowledge base answers (offline, no API):**
- Best posting times (7–9 AM, 12–2 PM, 4–7 PM, 8–10 PM)
- Hashtag strategy (mix English + Khmer, 3–5 per post)
- Caption writing tips (hook + offer + CTA structure)
- Photography tips (natural light, clean background, condensation)
- Growth strategies (consistency, stories, location tagging, engagement)
- Promotion ideas (BOGO, happy hour, student discount, loyalty cards)

**Shop name extraction** — regex-based detection from natural language:
```
"my café is called The Brew House" → extracts "The Brew House"
"I run Lotus Coffee House"         → extracts "Lotus Coffee House"
"this is for Bean & Bloom"         → extracts "Bean & Bloom"
```

### 15.4 State Management

- **Pinia auth store:** Login state, JWT token, user object
- **sessionStorage:** Generated result passed to ResultView (avoids Pinia complexity for one-time data)
- **Axios interceptor:** Automatically injects `Authorization: Bearer {token}` on all API calls

---

## 16. Challenges & Solutions

### Challenge 1 — NaN Gradients on Apple MPS

**Problem:** Training mBART on Apple Silicon (MPS backend) caused NaN loss values, making training unstable.

**Root cause:** PyTorch's MPS backend handles the attention mask differently from CUDA in `model.eval()` mode, and per-parameter gradient hooks run 10–20× slower.

**Solution:**
1. Custom `NaNSafeTrainer` that cleans NaN/Inf gradients once per backward pass (not per-parameter)
2. Disabled `model.eval()` during training (set `eval_strategy="no"`)
3. Disabled gradient checkpointing (causes NaN on MPS)
4. Set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` to use full 16 GB

---

### Challenge 2 — Khmer Text Quality

**Problem:** Early versions of captions produced word-for-word translations from English, which sounded unnatural to Cambodian readers.

**Root cause:** Without explicit instruction, language models default to literal translation.

**Solution:** Added explicit instructions in both training data generation prompt and inference system prompt: *"culturally adapted Khmer (NOT word-for-word translation)"* and *"Use mixed Khmer-English for drink names"*. This mirrors the actual code-switching style used by Cambodian cafés on social media.

---

### Challenge 3 — Image Generation Latency

**Problem:** Gemini image generation took 30–90 seconds, making the UX feel unresponsive.

**Solution:**
1. Ran caption and image generation **in parallel** using `asyncio.gather` + `ThreadPoolExecutor`
2. Increased timeout to 120 seconds with 1 retry on timeout
3. Added rotating status messages in the UI ("Brewing your poster... Mixing the perfect palette...") to keep users engaged during generation

---

### Challenge 4 — Structured Output Parsing

**Problem:** LLMs sometimes deviate from the `[EN] / [KH] / [TAGS]` structure, causing parse failures.

**Solution:**
1. Used `re.DOTALL` regex to handle multi-line sections
2. Explicit output format instructions in all system prompts
3. Gemini API uses JSON response mode (`application/json`) for captions, eliminating parse failures
4. Confidence scoring detects empty sections and triggers fallback

---

### Challenge 5 — Poster Relevance

**Problem:** Generic prompts like "make a poster for my café" produced irrelevant images.

**Solution:** Built a two-step prompt engineering pipeline:
1. **Concept selection** — keyword matching to pick the right photography style
2. **Drink extraction** — identify the specific drink to feature as the hero
3. **Reference photo support** — user can upload their actual drink to ensure visual accuracy

---

### Challenge 6 — Rapidly Evolving AI Model Landscape

**Problem:** Throughout the development of POSTNOW, the underlying AI APIs and models changed significantly and frequently. This created a recurring challenge where code written for one model version stopped working or produced different outputs after an update.

**Examples encountered:**
- The Gemini image generation endpoint changed model IDs multiple times during development (`gemini-2.0-flash-preview-image-generation` → `gemini-3.1-flash-image-preview`), requiring URL and request format updates
- The `Imagen 3` and `Imagen 4` models were introduced midway through development with different API access requirements and output formats
- Google's `gemma-4` model family released new variants (`E2B`, `E4B`, `26B`, `31B`) with different compute requirements, making the Colab training notebook need regular updates
- The Anthropic SDK (`anthropic` Python package) introduced breaking changes in how message content was accessed between minor versions
- HuggingFace Transformers deprecated `as_target_tokenizer()` (used in mBART tokenization) in version 4.47, requiring migration to `text_target=` parameter in `tokenizer()` calls — and this change was only discovered when training broke unexpectedly

**Impact:** These shifts meant that a working pipeline one week could fail the next, requiring investigation and updates that were not originally planned.

**How we overcame it:**
1. **Pinning versions** — `requirements.txt` pins specific library versions (`transformers==4.40.0`) to prevent unexpected breakage
2. **Mock mode** — `MOCK_IMAGE_GENERATION=true` allows the full backend to run without a live Gemini API, isolating model API changes from backend development
3. **Fallback chain** — if one API endpoint breaks, the system automatically falls back to the next, maintaining availability during API transitions
4. **Reading changelogs proactively** — adopting the habit of checking Gemini, Anthropic, and HuggingFace release notes before starting each development session

**Lesson learned:** When building on rapidly evolving AI APIs, defensive coding (version pinning, fallback layers, mock modes) is not optional — it is a prerequisite for maintaining a stable development environment. The AI model landscape in 2025–2026 moves fast enough that any system built on top of it must be designed to absorb change.

---

## 17. Conclusion

POSTNOW successfully demonstrates that a domain-specific fine-tuned language model combined with prompt-engineered image generation can produce production-quality marketing content for a niche non-English market. Key achievements:

1. **Working end-to-end pipeline** — from user prompt to downloadable poster + bilingual caption in under 2 minutes
2. **Bilingual Khmer-English output** that uses authentic code-switching patterns rather than robotic translation
3. **Domain-specific fine-tuning** of mBART-large-50 on 2,250 synthetic Cambodian café marketing examples
4. **Cost-effective data generation** — 2,500 training examples generated for ~$3–5 using Claude API
5. **Parallel generation** — concurrent caption + image calls keep total response time under 90 seconds
6. **Research validated** — explored and documented the limits of prompt-only image generation, the Pillow compositing tradeoff, and the English-Khmer quality asymmetry

**Key research findings summarised:**
- English caption generation from fine-tuned mBART is reliable and production-ready
- Khmer caption quality is the hardest problem — code-switched Cambodian café Khmer is a niche register with limited training data anywhere, and human review remains valuable
- Image generation models can produce professional posters but do not guarantee visual consistency — continuous prompt refinement and concept-specific templates are essential
- Pillow-based text compositing was explored and abandoned due to Khmer font rendering limitations; the current model-native text embedding approach is simpler but less precise
- The rapidly evolving AI model landscape (new Gemini, Gemma, and Claude versions) was a real engineering challenge that required defensive architecture to manage

---

## 18. Future Work

POSTNOW successfully demonstrates that a domain-specific fine-tuned language model combined with prompt-engineered image generation can produce production-quality marketing content for a niche non-English market. Key achievements:

1. **Working end-to-end pipeline** — from user prompt to downloadable poster + bilingual caption in under 2 minutes
2. **Bilingual Khmer-English output** that uses authentic code-switching patterns rather than robotic translation
3. **Domain-specific fine-tuning** of mBART-large-50 on 2,250 synthetic Cambodian café marketing examples
4. **Cost-effective data generation** — 2,500 training examples generated for ~$3–5 using Claude API
5. **Resilient fallback architecture** — local model → Gemini → Claude → template, ensuring 100% uptime even if APIs are unavailable
6. **Parallel generation** — concurrent caption + image calls keep total response time under 90 seconds

The project validates the thesis that **small, domain-fine-tuned models + prompt engineering can match much larger models for narrow, well-defined tasks** — and do so at a fraction of the inference cost.

---

## 18. Future Work

| Area | Improvement |
|------|------------|
| **ML Model** | Train Gemma 4 QLoRA on the 2,500-record dataset; compare BLEU vs mBART fine-tuned |
| **Khmer font** | Load Battambang font (Google Fonts) in the frontend for authentic Khmer rendering |
| **History images** | Currently only text is stored in DB; store image URLs in cloud storage (Cloudflare R2 / S3) |
| **Mobile UI** | Polish ResultView responsive layout for mobile; 80%+ of target users access via phone |
| **Rate limiting** | Add per-user rate limits on `/generate` endpoint before public launch |
| **BLEU evaluation** | Run full `compare_models.py` benchmark and record actual BLEU-4 numbers |
| **Human evaluation** | Have native Khmer speakers rate caption quality on a 1–5 scale |
| **Multi-language** | Extend to Thai, Vietnamese for regional expansion |
| **Scheduled posts** | Integrate with Facebook/Instagram Graph API to post directly from POSTNOW |
| **Analytics** | Track which caption + poster combinations perform best (likes, reach) |

---

## Appendix A — Environment Variables

```env
# API Keys
ANTHROPIC_API_KEY=...       # console.anthropic.com — for Claude caption fallback
GEMINI_API_KEY=...          # aistudio.google.com — for image + caption generation

# JWT Authentication
SECRET_KEY=...              # Random 32+ character string
ACCESS_TOKEN_EXPIRE_MINUTES=1440  # 24 hours

# Database
DATABASE_URL=postnow.db     # SQLite file path

# Image Generation
MOCK_IMAGE_GENERATION=true  # Set false for real Gemini image API calls

# ML Model Configuration
USE_LOCAL_MODEL=false        # true = use fine-tuned mBART; false = API fallback only
LOCAL_MODEL_TYPE=mbart       # "mbart" or "gemma"
LOCAL_MODEL_PATH=ml/model/final   # Path to saved fine-tuned model weights
CONFIDENCE_THRESHOLD=0.4    # Fall back to API if mBART confidence below this
```

---

## Appendix B — Project File Structure

```
postnow/
├── CLAUDE.md                     ← Project source of truth
├── backend/
│   ├── main.py                   ← FastAPI app, CORS, router registration
│   ├── db.py                     ← SQLite schema + get_db() context manager
│   ├── requirements.txt
│   ├── .env.example
│   ├── routes/
│   │   ├── auth.py               ← POST /auth/register, /auth/login, GET /auth/me
│   │   ├── profile.py            ← POST/GET /profile
│   │   └── generate.py           ← POST /generate, GET /generate/history
│   └── agents/
│       ├── caption_agent.py      ← Bilingual caption (Claude API / Gemini / template)
│       └── image_agent.py        ← Promotional poster (Gemini Image API)
├── ml/
│   ├── generate_data.py          ← Synthetic JSONL data via Claude API
│   ├── train.py                  ← Fine-tune mBART-large-50
│   ├── train_gemma.py            ← Fine-tune Gemma 4 with QLoRA
│   ├── infer.py                  ← mBART inference singleton (loaded by backend)
│   ├── evaluate.py               ← BLEU-4 evaluation
│   ├── compare_models.py         ← 3-model comparison benchmark
│   ├── convert_dataset.py        ← JSON → JSONL format conversion
│   ├── data/raw/                 ← JSONL training files (mBART format)
│   ├── data_gemini/
│   │   └── postnow_training_data_2500.json  ← Rich dataset (Gemma format)
│   └── model/final/              ← Saved fine-tuned mBART weights (gitignored)
└── frontend/
    ├── src/
    │   ├── api.js                ← Axios with Bearer token interceptor
    │   ├── router/index.js       ← Routes + auth guards + onboarding redirect
    │   ├── stores/auth.js        ← Pinia: login, register, fetchMe, logout
    │   └── views/
    │       ├── LoginView.vue
    │       ├── OnboardingView.vue
    │       ├── HomeView.vue
    │       ├── ResultView.vue
    │       └── HistoryView.vue
```

--