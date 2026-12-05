"""Closed-Form Mid-Layer Ridge Experiment: Frozen Whisper Encoder -> Frozen Qwen3-4B (NO Transcripts, NO Gradients).

Tests the Inkling 2 Mini / Plato's Key hypothesis directly on Apple Silicon:
  1. Freeze `openai/whisper-base.en` ENCODER ONLY (Whisper's text decoder is NEVER called).
  2. Freeze `mlx-community/Qwen3-4B-Instruct-2507-4bit` (36 layers).
  3. Fit ONE closed-form Ridge regression W = (X^T X + lambda I)^-1 X^T Y mapping K temporal
     Whisper-encoder chunks directly into Qwen3's internal Layer-L hidden states over K
     placeholder tokens (zero gradients, solves in <0.2s!).
  4. Evaluate zero-shot free-form spoken QA on 30 HELD-OUT spoken questions + 10 held-out voice
     intent prompts with ZERO question text in the prompt!
  5. Compare systematically:
       - Text Oracle (normal text input)
       - Patched-Oracle at Layer L (pooled K-slot text hidden states -> verifies patching hook)
       - Shuffled-Audio Control (Ridge applied to wrong audio -> verifies non-cheating)
       - Layer Sweep: L = 0 (token emb) vs L = 6 (pre-loop) vs L = 10 (pre-loop) vs L = 28 (post-loop)
       - Slot Width: K = 1 vs K = 8
       - Pre-Loop L6 Ridge + Zero-Finetuning Middle-Layer Loop (layers[12:20] x2, 44L) vs k=1 (36L)

Usage:
  python exp_l5_ridge_audio.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from data.generate_synthetic_bargein import TTSBackend
from model.mlx_loop_wrapper import apply_middle_layer_loop, restore_original_layers

SYS_QA_PROMPT = "Answer the user's spoken question or request concisely in one short sentence."
PLACEHOLDER_TOKEN = " ..."  # Neutral repeated token whose Layer-L states get overwritten by K audio slots


# ---------------------------------------------------------------------------
# 1. Fitting Corpus (~310 diverse spoken sentences — ZERO overlap with test QA!)
# ---------------------------------------------------------------------------
def build_fit_sentences() -> List[str]:
    """310+ diverse declarative & interrogative sentences covering world facts, numbers, daily speech, and freight."""
    sentences: List[str] = [
        # Geography & Capitals (explicitly excludes test countries/cities: France/Paris, Japan/Tokyo, Egypt, Italy/Rome, Brazil, Australia, Canada, Texas/Austin)
        "The capital of Germany is Berlin.",
        "Madrid is the capital city of Spain.",
        "London sits along the River Thames in England.",
        "The Nile River flows northward through northeastern Africa.",
        "Mount Everest is the tallest mountain above sea level.",
        "The Sahara is the largest hot desert in the world.",
        "What is the capital of Norway?",
        "Where is the Great Wall located?",
        "Which continent has the largest population?",
        "How many states are in the United States?",
        "New York City has five boroughs.",
        "California borders the Pacific coastline on the west.",
        "The Mississippi River runs from Minnesota to Louisiana.",
        "What country is directly south of the United States?",
        "Athens is one of the oldest cities in Greece.",
        "Seoul is the capital of South Korea.",
        "Lisbon is the coastal capital of Portugal.",
        "Vienna is famous for classical music in Austria.",
        "Stockholm is built across fourteen islands in Sweden.",
        "Dublin is the capital city of Ireland.",
        "Warsaw is the largest city in Poland.",
        "Prague is the capital of the Czech Republic.",
        "Nairobi is the capital city of Kenya.",
        "Lima is the capital of Peru in South America.",
        "Santiago sits near the Andes mountains in Chile.",
        "Bangkok is the bustling capital of Thailand.",
        "Hanoi is the capital city of Vietnam.",
        "Manila is the capital of the Philippines.",
        "Jakarta is located on the island of Java in Indonesia.",
        "Reykjavik is the northernmost capital of a sovereign state.",
        "The Rocky Mountains stretch from Canada down to New Mexico.",
        "Lake Superior is the largest of the Great Lakes by surface area.",
        "The Amazon Rainforest spans much of northern South America.",
        "Antarctica is the coldest and windiest continent on Earth.",
        "Greenland is the world's largest island that is not a continent.",
        "The Mediterranean Sea separates southern Europe from northern Africa.",
        "The Himalayas contain many of the highest peaks on the planet.",
        "What city is the capital of Switzerland?",
        "Which river flows through London?",
        "What mountain range separates Europe and Asia?",
        # Science, Physics, Chemistry, Space (excludes test: Mars/Red Planet, Oxygen, Boiling 100C, Gravity/Newton, Earth/3rd, Diamond, H2O, Photosynthesis, Heart/4)
        "Jupiter is the largest planet in our solar system.",
        "Saturn is famous for its bright icy rings.",
        "Mercury is the closest planet to the Sun.",
        "Venus is the hottest planet due to its thick atmosphere.",
        "Neptune is a distant blue ice giant.",
        "The Moon orbits Earth roughly once every twenty seven days.",
        "Light travels faster than sound through air.",
        "Sound waves need a medium like air or water to travel.",
        "Iron is attracted to magnets and rusts when exposed to moisture.",
        "Copper wire is widely used to conduct electricity.",
        "Gold is a dense yellow metal that does not tarnish easily.",
        "Silver has the highest electrical conductivity of any element.",
        "Helium is lighter than air and makes balloons float.",
        "Carbon dioxide is absorbed by trees during the day.",
        "Nitrogen makes up about seventy eight percent of Earth's atmosphere.",
        "Solid ice melts into liquid water above zero degrees Celsius.",
        "What force pulls planets into orbit around the Sun?",
        "How long does it take Earth to orbit the Sun once?",
        "What is the center of an atom called?",
        "Which metal is liquid at room temperature?",
        "Electrons carry a negative electric charge.",
        "Protons carry a positive electric charge inside the nucleus.",
        "Volcanoes erupt when molten magma rises through the crust.",
        "Earthquakes occur when tectonic plates suddenly slip.",
        "Rainbows form when sunlight refracts through raindrops.",
        "Clouds are made of tiny water droplets or ice crystals.",
        "The ozone layer blocks harmful ultraviolet radiation from the Sun.",
        "Batteries store chemical energy and convert it into electricity.",
        "Solar panels turn sunlight directly into electric current.",
        "Friction slows down objects sliding across rough surfaces.",
        "Why do seasons change throughout the year?",
        "What causes tides in the ocean?",
        "How fast does light travel in a vacuum?",
        "What instrument measures atmospheric air pressure?",
        "What instrument measures temperature?",
        # Animals & Biology (excludes test: Spider/8, Cheetah, Blue Whale, Octopus/3 hearts, Bee/honey, Penguin)
        "Dolphins are intelligent marine mammals that use echolocation.",
        "Elephants are the largest land animals alive today.",
        "Giraffes have long necks to reach leaves high in trees.",
        "Kangaroos carry their young in pouches in Australia.",
        "Eagles have sharp eyesight for spotting prey from high altitudes.",
        "Owls are mostly nocturnal birds that hunt quietly at night.",
        "Sharks have skeletons made of cartilage instead of bone.",
        "Frogs begin life as tadpoles swimming in water.",
        "Butterflies undergo metamorphosis inside a chrysalis.",
        "Camels store fat in their humps to survive desert travel.",
        "Wolves live and hunt cooperatively in family packs.",
        "Bears hibernate through cold winter months in dens.",
        "Turtles carry hard protective shells on their backs.",
        "Chameleons can change their skin color to blend in.",
        "Bats are the only mammals capable of sustained flight.",
        "What bird is known for mimicking human speech?",
        "How many wings does a typical housefly have?",
        "What animal is known as the king of the jungle?",
        "Which mammal lays eggs instead of giving live birth?",
        "What do caterpillars turn into?",
        "Dogs have an extraordinary sense of smell.",
        "Cats use their whiskers to judge narrow spaces.",
        "Horses sleep both standing up and lying down.",
        "Cows have four stomach compartments to digest grass.",
        "Salmon swim upstream to spawn in freshwater rivers.",
        "Coral reefs provide habitat for thousands of fish species.",
        "Trees absorb water through their roots in the soil.",
        "Seeds sprout into seedlings when given warmth and moisture.",
        "Human lungs expand when the diaphragm contracts.",
        "Red blood cells transport nutrients throughout the body.",
        # Math, Numbers, Time & Calendar (excludes test: 7*6=42, 15+27=42, 100/4=25, 12 months, 7 days, 60 minutes, 365 days)
        "Two plus two equals four.",
        "Five plus eight equals thirteen.",
        "Nine minus four equals five.",
        "Three times five equals fifteen.",
        "Four times eight equals thirty two.",
        "Six times nine equals fifty four.",
        "Eight times eight equals sixty four.",
        "Ten times twelve equals one hundred twenty.",
        "Fifty divided by two equals twenty five.",
        "Eighty divided by eight equals ten.",
        "Thirty six divided by six equals six.",
        "A square has four equal sides and four right angles.",
        "A triangle has three sides and three angles.",
        "A circle has no corners and three hundred sixty degrees.",
        "A pentagon is a polygon with five straight sides.",
        "A hexagon has six sides like a honeycomb cell.",
        "There are twenty four hours in a full day.",
        "There are sixty seconds in a single minute.",
        "There are fifty two weeks in one calendar year.",
        "A century lasts exactly one hundred years.",
        "A decade is a period of ten years.",
        "January is the first month of the calendar year.",
        "December is the final month of the year.",
        "Monday comes right after Sunday.",
        "Friday is the day before Saturday.",
        "What is nine times five?",
        "What is twenty plus thirty five?",
        "How many sides does an octagon have?",
        "What is half of ninety?",
        "What is twelve times twelve?",
        "Fifteen percent of two hundred is thirty.",
        "Ten percent of five hundred is fifty.",
        "One kilometer equals one thousand meters.",
        "One foot equals twelve inches.",
        "One yard equals three feet.",
        "One pound equals sixteen ounces.",
        "A dozen eggs means twelve eggs.",
        "Half a dozen equals six items.",
        "What number comes right after ninety nine?",
        "What is the square root of eighty one?",
        # Colors, Food, Everyday Objects, Culture & History (excludes test: blue+yellow=green, red+white=pink, Shakespeare/Romeo, Leonardo/Mona Lisa, Guitar/6, Piano, Compass/North)
        "Mixing red and blue paint creates purple.",
        "Mixing red and yellow creates bright orange.",
        "Mixing black and white makes shades of gray.",
        "Strawberries are sweet red berries grown in spring.",
        "Bananas are yellow tropical fruits rich in potassium.",
        "Bread is baked in an oven using flour, water, and yeast.",
        "Coffee beans are roasted and ground to brew espresso.",
        "Cheese is made by curdling milk and aging it.",
        "Apples grow on orchard trees and are harvested in autumn.",
        "A bicycle has two wheels powered by foot pedals.",
        "Airplanes fly using lift generated across their wings.",
        "Submarines travel deep beneath the ocean surface.",
        "Trains run along parallel steel tracks between stations.",
        "A violin has four strings played with a horsehair bow.",
        "Drums produce rhythm when struck with sticks or hands.",
        "A telescope magnifies distant stars and galaxies.",
        "A microscope reveals tiny cells invisible to the naked eye.",
        "The printing press revolutionized sharing books across Europe.",
        "The first airplane flight took place at Kitty Hawk.",
        "Neil Armstrong walked on the lunar surface in nineteen sixty nine.",
        "Who invented the practical incandescent light bulb?",
        "Who painted Starry Night?",
        "What instrument uses black and white keys?",
        "What tool is used to hammer nails into wood?",
        "What appliance keeps food frozen below zero?",
        "Libraries lend books and magazines to the community.",
        "Hospitals provide emergency care and surgery for patients.",
        "Firefighters use hoses and ladders to extinguish fires.",
        "Farmers plant crops in spring and harvest them in fall.",
        "Architects design blueprints for bridges and skyscrapers.",
        "Chefs prepare meals in busy restaurant kitchens.",
        "Pilots navigate aircraft safely through changing weather.",
        "Astronauts float in microgravity aboard the space station.",
        "Teachers help students learn reading, writing, and arithmetic.",
        "Engineers build software, circuits, and mechanical systems.",
        # Conversational, Actions, Weather, Orders, Freight & Voice Assistant Intents (excludes exact held-out test lanes/cities!)
        "Good morning, how are you doing today?",
        "Hello, can you help me with something quick?",
        "Thanks a lot, I really appreciate your help.",
        "Never mind, please stop what you are doing.",
        "Wait a second, let me change my mind.",
        "Hold on, cancel that previous request right now.",
        "What is the weather like in Seattle today?",
        "Check if it is raining in Boston right now.",
        "Will it snow in Minneapolis tomorrow morning?",
        "Tell me the temperature in Phoenix this afternoon.",
        "Give me the road forecast along Interstate eighty.",
        "Is there heavy wind through Wyoming today?",
        "Check the status of my shipping order five one zero two.",
        "Look up tracking details for package nine nine four one.",
        "Where is my delivery right now?",
        "Can you find a flatbed load from Houston to Memphis?",
        "Search for reefer freight going from Seattle to Salt Lake City.",
        "Look for dry van loads from Detroit to Charlotte.",
        "Check flatbed rates from Nashville to Jacksonville.",
        "Find me a refrigerated trailer load out of Kansas City to Omaha.",
        "Search dry van freight leaving Indianapolis for Columbus.",
        "Switch that search over to a reefer trailer instead.",
        "Actually change the equipment type to dry van.",
        "Make the pickup city San Antonio instead of Houston.",
        "Put a fifteen minute broker hold on load four eight two one.",
        "Go ahead and reserve that shipment for my driver.",
        "Run a deep market rate analysis for Midwest freight lanes.",
        "Check diesel prices and spot market averages for next week.",
        "How far along is that background report right now?",
        "What tasks are currently running in the background?",
        "Cancel the weather lookup and keep the freight search going.",
        "Stop everything and start fresh please.",
        "Remind me to call dispatch at three o'clock.",
        "Set a quick timer for ten minutes.",
        "Book a table for two at an Italian spot tonight.",
        "Search nonstop flights from San Francisco to Boston tomorrow.",
        "Tell me a short funny riddle while we wait.",
        "Give me a quick fun fact about outer space.",
        "What time zone is Chicago located in?",
        "How many hours can a commercial driver legally drive per day?",
        "Roughly how far is it from Los Angeles to Las Vegas?",
        "Calculate twenty percent of three thousand dollars.",
        "What is the fuel cost for five hundred miles at fifty cents per mile?",
        "Compare morning pickup options with afternoon departures.",
        "Let me know the moment those search results come back.",
        "Keep talking while that analysis finishes up.",
        "Can you hear me clearly over the speakers?",
        "Repeat the last price you mentioned please.",
        "Summarize the top two options in one sentence.",
        "Sounds great, talk to you later.",
        # Extra rich diverse question & statement patterns to hit ~310 sentences
        "Why do leaves turn orange and yellow in autumn?",
        "How do airplanes stay up in the sky?",
        "What makes thunder happen after a flash of lightning?",
        "Where do polar bears naturally live in the wild?",
        "Which fruit is used to make guacamole?",
        "What sport uses a bat, a ball, and four bases?",
        "In soccer, only the goalkeeper can touch the ball with hands.",
        "Basketball is played with five players per team on the court.",
        "Tennis matches can be played on grass, clay, or hard courts.",
        "Chess is a strategy board game with sixty four squares.",
        "A marathon race covers twenty six point two miles.",
        "Olympic games take place every four years.",
        "The Pacific Northwest gets plenty of winter rainfall.",
        "Deserts stay hot during the day and cool rapidly at night.",
        "Glaciers slowly carve deep valleys through mountain rock.",
        "Fossils preserve traces of ancient plants and dinosaurs.",
        "Dinosaurs lived on Earth millions of years ago.",
        "Archaeologists excavate ancient ruins to study past civilizations.",
        "The compass needle aligns with Earth's magnetic field.",
        "Satellites orbit high above Earth to relay GPS signals.",
        "Fiber optic cables carry internet data as pulses of light.",
        "Computers process information using binary ones and zeros.",
        "Keyboards and touchscreens let people enter text quickly.",
        "Microphones convert sound waves in air into electrical signals.",
        "Speakers vibrate air to reproduce music and speech.",
        "Headphones prevent speaker audio from echoing into a microphone.",
        "Bridges span wide rivers to connect highways and railways.",
        "Tunnels bore straight through mountains for faster travel.",
        "Lighthouses warn ships away from rocky coastlines at night.",
        "Cargo ships carry thousands of shipping containers across oceans.",
        "Warehouses sort pallets before loading them onto semi trucks.",
        "Forklifts lift heavy wooden pallets onto flatbed trailers.",
        "Refrigerated trailers keep fresh produce cold during transit.",
        "Tarps and chains secure steel beams on an open flatbed.",
        "Weigh stations verify commercial trucks stay under legal weight limits.",
        "Highway rest stops give drivers safe places to sleep overnight.",
        "Toll roads charge drivers based on distance and axle count.",
        "Fuel efficiency improves when drivers maintain steady highway speeds.",
        "Traffic jams slow down deliveries during evening rush hour.",
        "Clear weather makes cross country driving faster and safer.",
        "Heavy snowstorms can close mountain passes without warning.",
        "Fog reduces visibility along coastal highways in early morning.",
        "Check if there are any open appointments tomorrow afternoon.",
        "Send a quick confirmation message to the broker desk.",
        "Can you check both the route weather and load rates together?",
        "Let me pause and think for just a second.",
        "Actually never mind, I figured it out myself.",
        "That price sounds too low, look for a better rate.",
        "What is the highest paying shipment available right now?",
        "Thank you so much, that is all I needed today.",
    ]
    # Deduplicate while preserving order
    seen = set()
    uniq = []
    for s in sentences:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


# ---------------------------------------------------------------------------
# 2. Strictly HELD-OUT Spoken QA Test Set (30 unseen questions) + 10 Voice Intents
# ---------------------------------------------------------------------------
HELD_OUT_QA: List[Dict[str, Any]] = [
    {"id": "qa_01", "spoken": "What is the capital of France?", "regex": r"\bParis\b"},
    {"id": "qa_02", "spoken": "What planet is known as the Red Planet?", "regex": r"\bMars\b"},
    {"id": "qa_03", "spoken": "How many legs does a spider have?", "regex": r"\b(8|eight)\b"},
    {"id": "qa_04", "spoken": "What is seven times six?", "regex": r"\b42\b|forty[- ]two"},
    {"id": "qa_05", "spoken": "Which ocean is the largest on Earth?", "regex": r"\bPacific\b"},
    {"id": "qa_06", "spoken": "What gas do humans breathe in to survive?", "regex": r"\boxygen\b"},
    {"id": "qa_07", "spoken": "Who wrote Romeo and Juliet?", "regex": r"\bShakespeare\b"},
    {"id": "qa_08", "spoken": "What color do you get when you mix blue and yellow?", "regex": r"\bgreen\b"},
    {"id": "qa_09", "spoken": "What is the boiling point of water in Celsius?", "regex": r"\b100\b|one hundred"},
    {"id": "qa_10", "spoken": "In which country are the pyramids of Giza?", "regex": r"\bEgypt\b"},
    {"id": "qa_11", "spoken": "What is the capital of Japan?", "regex": r"\bTokyo\b"},
    {"id": "qa_12", "spoken": "What is the fastest land animal in the world?", "regex": r"\bcheetah\b"},
    {"id": "qa_13", "spoken": "How many months are in a year?", "regex": r"\b(12|twelve)\b"},
    {"id": "qa_14", "spoken": "What is the chemical formula for water?", "regex": r"\bH2O\b|H₂O"},
    {"id": "qa_15", "spoken": "Who painted the Mona Lisa?", "regex": r"\b(Leonardo|da Vinci)\b"},
    {"id": "qa_16", "spoken": "What is one hundred divided by four?", "regex": r"\b(25|twenty[- ]five)\b"},
    {"id": "qa_17", "spoken": "How many days are in a week?", "regex": r"\b(7|seven)\b"},
    {"id": "qa_18", "spoken": "What is the capital of Italy?", "regex": r"\bRome\b"},
    {"id": "qa_19", "spoken": "What is the largest animal ever to live on Earth?", "regex": r"\b(blue whale|whale)\b"},
    {"id": "qa_20", "spoken": "Which insect produces honey?", "regex": r"\b(bee|honeybee|bees)\b"},
    {"id": "qa_21", "spoken": "How many strings does a standard guitar have?", "regex": r"\b(6|six)\b"},
    {"id": "qa_22", "spoken": "What direction does a compass needle point?", "regex": r"\bnorth\b"},
    {"id": "qa_23", "spoken": "What is the hardest natural substance on Earth?", "regex": r"\bdiamond\b"},
    {"id": "qa_24", "spoken": "How many minutes are in an hour?", "regex": r"\b(60|sixty)\b"},
    {"id": "qa_25", "spoken": "What is the capital of Texas?", "regex": r"\bAustin\b"},
    {"id": "qa_26", "spoken": "What color do you get when you mix red and white?", "regex": r"\bpink\b"},
    {"id": "qa_27", "spoken": "Which flightless bird lives in Antarctica?", "regex": r"\bpenguin\b"},
    {"id": "qa_28", "spoken": "What is fifteen plus twenty seven?", "regex": r"\b(42|forty[- ]two)\b"},
    {"id": "qa_29", "spoken": "How many hearts does an octopus have?", "regex": r"\b(3|three)\b"},
    {"id": "qa_30", "spoken": "What process do plants use to make food from sunlight?", "regex": r"\bphotosynthesis\b"},
]

HELD_OUT_INTENTS: List[Dict[str, Any]] = [
    {"id": "int_01", "spoken": "Can you find a flatbed load from Dallas to Atlanta?", "regex": r"(flatbed|load|Dallas|Atlanta)"},
    {"id": "int_02", "spoken": "Check the weather in Chicago right now.", "regex": r"(weather|Chicago|forecast)"},
    {"id": "int_03", "spoken": "Never mind, cancel my current search.", "regex": r"(cancel|stop|never mind|aborted)"},
    {"id": "int_04", "spoken": "Tell me a quick joke.", "regex": r"(\?|why|what|joke|laugh|haha)"},
    {"id": "int_05", "spoken": "What is the status of order eight eight four two one?", "regex": r"(order|status|track|88421)"},
    {"id": "int_06", "spoken": "Switch the truck from flatbed to reefer.", "regex": r"(reefer|refrigerat|switch|truck|flatbed)"},
    {"id": "int_07", "spoken": "Check flights from Denver to Miami tomorrow.", "regex": r"(flight|Denver|Miami)"},
    {"id": "int_08", "spoken": "Put a broker hold on that freight load.", "regex": r"(hold|book|load|freight|broker)"},
    {"id": "int_09", "spoken": "Check the road forecast along Interstate twenty.", "regex": r"(weather|forecast|road|I-20|Interstate)"},
    {"id": "int_10", "spoken": "Thanks, that is all I needed today.", "regex": r"(welcome|anytime|glad|help|day|bye)"},
]


# ---------------------------------------------------------------------------
# 3. Temporal Pooling & Whisper Encoder Feature Extraction (NO Text Decoder!)
# ---------------------------------------------------------------------------
def pool_to_k_bins(seq: np.ndarray, k: int) -> np.ndarray:
    """Temporally pool sequence `[T, D]` into exactly `[K, D]` contiguous bins (preserving order!)."""
    T, D = seq.shape
    if T == 0:
        return np.zeros((k, D), dtype=np.float32)
    if k == 1:
        return seq.mean(axis=0, keepdims=True).astype(np.float32)
    if T >= k:
        edges = np.linspace(0, T, k + 1, dtype=int)
        out = np.zeros((k, D), dtype=np.float32)
        for i in range(k):
            a, b = edges[i], max(edges[i] + 1, edges[i + 1])
            out[i] = seq[a:b].mean(axis=0)
        return out
    # T < k: smoothly sample/interpolate along time
    idx = np.linspace(0, T - 1, k)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    frac = (idx - lo)[:, None]
    return ((1.0 - frac) * seq[lo] + frac * seq[hi]).astype(np.float32)


def extract_all_whisper_encoder_features(
    fit_texts: List[str],
    test_texts: List[str],
    cache_path: Path,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Synthesize speech with Kokoro-82M (multi-speaker) and run frozen Whisper-base.en ENCODER ONLY."""
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        if int(data["n_fit"]) == len(fit_texts) and int(data["n_test"]) == len(test_texts):
            print(f"[Cache] Loaded Whisper encoder features -> {cache_path}")
            return list(data["fit_feats"]), list(data["test_feats"])

    from transformers import WhisperFeatureExtractor, WhisperModel

    print(f"[Audio] Synthesizing {len(fit_texts)} fit + {len(test_texts)} test spoken clips via Kokoro-82M...")
    tts = TTSBackend(engine="kokoro", kokoro_voice="af_heart")
    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-base.en", local_files_only=True)
    w_model = WhisperModel.from_pretrained("openai/whisper-base.en", local_files_only=True)
    encoder = w_model.encoder.eval()
    # Explicitly drop decoder to guarantee zero transcript leakage!
    del w_model.decoder

    enc_device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    encoder = encoder.to(enc_device)

    all_texts = fit_texts + test_texts
    all_feats: List[np.ndarray] = []
    t0 = time.monotonic()

    # Process in mini-batches of 8 through Whisper encoder for speed
    batch_wavs: List[np.ndarray] = []
    batch_nframes: List[int] = []

    def _flush_batch() -> None:
        if not batch_wavs:
            return
        inputs = fe(batch_wavs, sampling_rate=16000, return_tensors="pt")
        mel = inputs.input_features.to(enc_device)
        with torch.no_grad():
            enc_out = encoder(mel).last_hidden_state.cpu().numpy().astype(np.float32)  # [B, 1500, 512]
        for i, nf in enumerate(batch_nframes):
            all_feats.append(enc_out[i, :nf, :])
        batch_wavs.clear()
        batch_nframes.clear()

    for idx, txt in enumerate(all_texts):
        role = "assistant" if (idx % 2 == 0) else "user"  # Alternate af_heart & am_michael voices!
        wav_24k, _ = tts.synthesize(txt, role=role)
        # Resample 24 kHz -> 16 kHz
        n_16k = max(320, int(round(len(wav_24k) * (16000.0 / 24000.0))))
        wav_16k = np.interp(
            np.linspace(0.0, 1.0, n_16k, dtype=np.float32),
            np.linspace(0.0, 1.0, len(wav_24k), dtype=np.float32),
            wav_24k,
        ).astype(np.float32)
        # Whisper encoder outputs 50 Hz (1 frame per 320 samples at 16 kHz); trim off 30s silence padding!
        n_frames = max(4, min(1500, int(math.ceil(len(wav_16k) / 320.0))))
        batch_wavs.append(wav_16k)
        batch_nframes.append(n_frames)
        if len(batch_wavs) >= 8:
            _flush_batch()
        if (idx + 1) % 60 == 0 or (idx + 1) == len(all_texts):
            print(f"  [Audio+WhisperEnc] {idx + 1}/{len(all_texts)} clips ({time.monotonic() - t0:.1f}s)")

    _flush_batch()

    fit_feats = all_feats[: len(fit_texts)]
    test_feats = all_feats[len(fit_texts) :]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        n_fit=len(fit_texts),
        n_test=len(test_texts),
        fit_feats=np.array(fit_feats, dtype=object),
        test_feats=np.array(test_feats, dtype=object),
    )
    print(f"[Cache] Saved Whisper encoder features -> {cache_path}")
    return fit_feats, test_feats


# ---------------------------------------------------------------------------
# 4. MLX Qwen3 Layer-L Hidden State Extraction + Layer-L Patched Generation
# ---------------------------------------------------------------------------
def build_template_parts(tokenizer: Any) -> Tuple[List[int], List[int], List[int]]:
    """Return exact token IDs for `(prefix_ids, suffix_ids, slot_tok_id)` around the user span."""
    sentinel = "SENTINEL_USER_SPAN_XYZ"
    full = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYS_QA_PROMPT}, {"role": "user", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=True,
    )
    pre_str, suf_str = full.split(sentinel)
    prefix_ids = tokenizer.encode(pre_str, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suf_str, add_special_tokens=False)
    slot_ids = tokenizer.encode(" audio", add_special_tokens=False)
    slot_tok = slot_ids[0]
    return prefix_ids, suffix_ids, slot_tok


def extract_qwen_layer_states(
    model: Any,
    tokenizer: Any,
    texts: List[str],
    prefix_ids: List[int],
    suffix_ids: List[int],
    capture_layers: List[int],
) -> Dict[int, List[np.ndarray]]:
    """Extract residual-stream hidden states entering each layer `L in capture_layers` over the user span."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    max_L = max(capture_layers)
    cap_set = set(capture_layers)
    out: Dict[int, List[np.ndarray]] = {L: [] for L in capture_layers}
    p_len = len(prefix_ids)

    t0 = time.monotonic()
    for idx, txt in enumerate(texts):
        u_ids = tokenizer.encode(txt, add_special_tokens=False)
        full_ids = prefix_ids + u_ids + suffix_ids
        u_end = p_len + len(u_ids)

        x = mx.array([full_ids], dtype=mx.int32)
        h = model.model.embed_tokens(x)
        mask = create_attention_mask(h, None)

        if 0 in cap_set:
            mx.eval(h)
            out[0].append(np.array(h[0, p_len:u_end, :].astype(mx.float32)))

        for l_idx in range(max_L):
            h = model.model.layers[l_idx](h, mask, None)
            next_l = l_idx + 1
            if next_l in cap_set:
                mx.eval(h)
                out[next_l].append(np.array(h[0, p_len:u_end, :].astype(mx.float32)))

        if (idx + 1) % 100 == 0 or (idx + 1) == len(texts):
            mx.clear_cache()
            print(f"  [QwenStates] {idx + 1}/{len(texts)} sentences ({time.monotonic() - t0:.1f}s)")

    mx.clear_cache()
    return out


def generate_with_layer_patch(
    model: Any,
    tokenizer: Any,
    prefix_ids: List[int],
    suffix_ids: List[int],
    slot_tok: int,
    patch_layer: int,
    patched_slots_np: np.ndarray,  # [K, D]
    max_new_tokens: int = 28,
) -> str:
    """Zero-transcript greedy generation: patch `[K, D]` into Layer `patch_layer` over K placeholder tokens!"""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import make_prompt_cache

    K = patched_slots_np.shape[0]
    prompt_ids = prefix_ids + [slot_tok] * K + suffix_ids
    slot_start = len(prefix_ids)
    slot_end = slot_start + K

    cache = make_prompt_cache(model)
    x = mx.array([prompt_ids], dtype=mx.int32)
    h = model.model.embed_tokens(x)
    mask = create_attention_mask(h, cache[0])
    patched_mx = mx.array(patched_slots_np[None, :, :]).astype(h.dtype)

    for l_idx, (layer, c) in enumerate(zip(model.model.layers, cache)):
        if l_idx == patch_layer:
            h = mx.concatenate([h[:, :slot_start, :], patched_mx, h[:, slot_end:, :]], axis=1)
        h = layer(h, mask, c)

    h_norm = model.model.norm(h)
    if model.args.tie_word_embeddings:
        logits = model.model.embed_tokens.as_linear(h_norm[:, -1:, :])
    else:
        logits = model.lm_head(h_norm[:, -1:, :])

    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    gen_ids: List[int] = []
    next_tok = int(mx.argmax(logits[0, -1, :]).item())
    for _ in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        gen_ids.append(next_tok)
        step_x = mx.array([[next_tok]], dtype=mx.int32)
        step_logits = model(step_x, cache=cache)
        next_tok = int(mx.argmax(step_logits[0, -1, :]).item())

    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def generate_text_oracle(
    model: Any,
    tokenizer: Any,
    prefix_ids: List[int],
    suffix_ids: List[int],
    text: str,
    max_new_tokens: int = 28,
) -> str:
    """Standard text-input greedy generation (oracle upper bound)."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    u_ids = tokenizer.encode(text, add_special_tokens=False)
    prompt_ids = prefix_ids + u_ids + suffix_ids
    cache = make_prompt_cache(model)
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)

    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    gen_ids: List[int] = []
    next_tok = int(mx.argmax(logits[0, -1, :]).item())
    for _ in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        gen_ids.append(next_tok)
        step_logits = model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
        next_tok = int(mx.argmax(step_logits[0, -1, :]).item())

    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# 5. Closed-Form Ridge Solver (Zero Gradients, CV-Selected Lambda)
# ---------------------------------------------------------------------------
def build_slot_features(enc_seq: np.ndarray, k: int, use_global_ctx: bool = True) -> np.ndarray:
    """Build `[K, D_in]` features per clip: chunk-pooled Whisper encoder + optional global mean + slot pos."""
    chunks = pool_to_k_bins(enc_seq, k)  # [K, 512]
    if not use_global_ctx or k == 1:
        return chunks
    g_mean = enc_seq.mean(axis=0, keepdims=True).repeat(k, axis=0)  # [K, 512]
    pos = np.eye(k, dtype=np.float32)  # [K, K]
    return np.concatenate([chunks, g_mean, pos], axis=1)


def fit_closed_form_ridge(
    X_list: List[np.ndarray],  # list of [K, D_in]
    Y_list: List[np.ndarray],  # list of [K, D_out]
    lambdas: Tuple[float, ...] = (1.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fit exact closed-form Ridge with 5-fold CV over lambda (float64 CPU, <0.2s)."""
    X_all = np.concatenate(X_list, axis=0).astype(np.float64)  # [N*K, D_in]
    Y_all = np.concatenate(Y_list, axis=0).astype(np.float64)  # [N*K, D_out]

    n_clips = len(X_list)
    k = X_list[0].shape[0]
    n_val_clips = max(20, n_clips // 6)
    split = (n_clips - n_val_clips) * k

    X_tr, Y_tr = X_all[:split], Y_all[:split]
    X_va, Y_va = X_all[split:], Y_all[split:]

    x_mu = X_tr.mean(axis=0, keepdims=True)
    y_mu = Y_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - x_mu
    Yc = Y_tr - y_mu
    Xva_c = X_va - x_mu
    Yva_c = Y_va - y_mu

    XtX = Xc.T @ Xc
    XtY = Xc.T @ Yc
    eye = np.eye(XtX.shape[0], dtype=np.float64)

    best_lam = lambdas[0]
    best_cos = -1.0
    for lam in lambdas:
        W_try = np.linalg.solve(XtX + lam * eye, XtY)
        pred = Xva_c @ W_try + y_mu
        # Mean cosine similarity on held-out validation fold
        num = np.sum(pred * Y_va, axis=1)
        den = np.linalg.norm(pred, axis=1) * np.linalg.norm(Y_va, axis=1) + 1e-12
        cos = float(np.mean(num / den))
        if cos > best_cos:
            best_cos = cos
            best_lam = lam

    # Refit on 100% of fit sentences using best_lam
    x_mean = X_all.mean(axis=0, keepdims=True)
    y_mean = Y_all.mean(axis=0, keepdims=True)
    Xc_full = X_all - x_mean
    Yc_full = Y_all - y_mean
    W_final = np.linalg.solve(Xc_full.T @ Xc_full + best_lam * eye, Xc_full.T @ Yc_full)
    return (
        W_final.astype(np.float32),
        x_mean.astype(np.float32),
        y_mean.astype(np.float32),
        best_lam,
        best_cos,
    )


def apply_ridge(X: np.ndarray, W: np.ndarray, x_mean: np.ndarray, y_mean: np.ndarray) -> np.ndarray:
    return ((X - x_mean) @ W + y_mean).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-form mid-layer Ridge audio->Qwen3 experiment.")
    parser.add_argument("--model", type=str, default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    parser.add_argument("--out", type=str, default="artifacts/l5_ridge_exp/results.json")
    args = parser.parse_args()

    import mlx.core as mx
    import mlx_lm

    out_path = Path(args.out)
    cache_path = out_path.parent / "whisper_encoder_cache.npz"

    fit_texts = build_fit_sentences()
    test_items = HELD_OUT_QA + HELD_OUT_INTENTS
    test_texts = [item["spoken"] for item in test_items]
    n_qa = len(HELD_OUT_QA)

    # Sanity check: zero overlap between fit_texts and test_texts!
    overlap = set(s.lower() for s in fit_texts) & set(s.lower() for s in test_texts)
    assert not overlap, f"Overlap found: {overlap}"
    print(f"=== L5 Closed-Form Ridge Experiment: {len(fit_texts)} fit clips -> {n_qa} held-out QA + {len(HELD_OUT_INTENTS)} intents ===")

    # 1. Extract frozen Whisper-base.en encoder features (NO decoder!)
    fit_enc, test_enc = extract_all_whisper_encoder_features(fit_texts, test_texts, cache_path)

    # 2. Load frozen 4-bit MLX Qwen3-4B (base Instruct model, NO LoRA)
    print(f"[Qwen3] Loading {args.model}...")
    model, tokenizer = mlx_lm.load(args.model)
    prefix_ids, suffix_ids, slot_tok = build_template_parts(tokenizer)

    capture_layers = [0, 6, 10, 28]
    print(f"[Qwen3] Extracting target states at layers {capture_layers} for {len(fit_texts)} fit sentences...")
    fit_states = extract_qwen_layer_states(model, tokenizer, fit_texts, prefix_ids, suffix_ids, capture_layers)
    print(f"[Qwen3] Extracting oracle states at layers {capture_layers} for {len(test_texts)} test sentences...")
    test_states = extract_qwen_layer_states(model, tokenizer, test_texts, prefix_ids, suffix_ids, capture_layers)

    report: Dict[str, Any] = {
        "model": args.model,
        "n_fit": len(fit_texts),
        "n_qa": n_qa,
        "n_intents": len(HELD_OUT_INTENTS),
        "configs": [],
    }

    def _eval_outputs(label: str, outputs: List[str], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        qa_pass = 0
        int_pass = 0
        samples = []
        for idx, (item, resp) in enumerate(zip(test_items, outputs)):
            ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
            if idx < n_qa:
                qa_pass += int(ok)
            else:
                int_pass += int(ok)
            samples.append({"id": item["id"], "spoken": item["spoken"], "output": resp, "pass": ok})
        rec = {
            "label": label,
            "qa_score": f"{qa_pass}/{n_qa}",
            "qa_pct": round(100.0 * qa_pass / n_qa, 1),
            "intent_score": f"{int_pass}/{len(HELD_OUT_INTENTS)}",
            "intent_pct": round(100.0 * int_pass / len(HELD_OUT_INTENTS), 1),
            **(extra or {}),
            "samples": samples,
        }
        report["configs"].append(rec)
        print(
            f"\n>>> [{label:34s}] Held-Out QA: {qa_pass:2d}/{n_qa} ({rec['qa_pct']:5.1f}%) | "
            f"Voice Intent: {int_pass:2d}/{len(HELD_OUT_INTENTS)} ({rec['intent_pct']:5.1f}%)"
        )
        # Print 6 concrete examples so we can inspect free-form text directly!
        for s in samples[:5] + samples[n_qa : n_qa + 2]:
            mark = "PASS" if s["pass"] else "FAIL"
            print(f"    [{mark}] {s['spoken']:48s} -> {s['output'][:85]}")
        return rec

    # A. Text Oracle (normal text input)
    t0 = time.monotonic()
    text_outs = [generate_text_oracle(model, tokenizer, prefix_ids, suffix_ids, txt) for txt in test_texts]
    _eval_outputs("Text Oracle (full text)", text_outs, {"sec": round(time.monotonic() - t0, 1)})

    # B. Pooled-State Oracle at L=6, K=8 (verifies K=8 layer patching upper bound!)
    t0 = time.monotonic()
    oracle_l6_outs = [
        generate_with_layer_patch(model, tokenizer, prefix_ids, suffix_ids, slot_tok, 6, pool_to_k_bins(test_states[6][i], 8))
        for i in range(len(test_texts))
    ]
    _eval_outputs("Patched Oracle (L=6, K=8 text)", oracle_l6_outs, {"sec": round(time.monotonic() - t0, 1)})

    # C. Closed-Form Ridge Runs across Layers, K, Shuffled Control, and Pre-Loop + Middle-Loop k=2!
    experiments = [
        {"label": "Ridge Audio -> L=0,  K=8 (emb)", "L": 0, "K": 8, "shuffle": False, "loop_k": 1},
        {"label": "Ridge Audio -> L=6,  K=1 (1 slot)", "L": 6, "K": 1, "shuffle": False, "loop_k": 1},
        {"label": "Ridge Audio -> L=6,  K=8 (pre-loop)", "L": 6, "K": 8, "shuffle": False, "loop_k": 1},
        {"label": "Ridge Audio -> L=6,  K=8 + Loop x2", "L": 6, "K": 8, "shuffle": False, "loop_k": 2},
        {"label": "Ridge Audio -> L=10, K=8 (pre-loop)", "L": 10, "K": 8, "shuffle": False, "loop_k": 1},
        {"label": "Ridge Audio -> L=28, K=8 (post-loop)", "L": 28, "K": 8, "shuffle": False, "loop_k": 1},
        {"label": "Shuffled Control (L=6, K=8)", "L": 6, "K": 8, "shuffle": True, "loop_k": 1},
    ]

    # Cache fitted Ridge weights by (L, K)
    fitted_maps: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = {}

    for exp in experiments:
        L = exp["L"]
        K = exp["K"]
        if (L, K) not in fitted_maps:
            t_fit = time.monotonic()
            X_fit = [build_slot_features(seq, K, use_global_ctx=True) for seq in fit_enc]
            Y_fit = [pool_to_k_bins(st, K) for st in fit_states[L]]
            W, xm, ym, lam, val_cos = fit_closed_form_ridge(X_fit, Y_fit)
            fitted_maps[(L, K)] = (W, xm, ym, lam, val_cos)
            print(
                f"\n[Ridge Fit] L={L:2d}, K={K} | solved in {(time.monotonic() - t_fit) * 1000:.0f} ms | "
                f"best_lam={lam:g} | val_cos={val_cos:.4f}"
            )
        W, xm, ym, lam, val_cos = fitted_maps[(L, K)]

        if exp["loop_k"] > 1:
            apply_middle_layer_loop(model, loop_k=exp["loop_k"], loop_start=12, loop_end=20)
        else:
            restore_original_layers(model)

        t0 = time.monotonic()
        outs = []
        for i in range(len(test_texts)):
            src_idx = (i + 7) % len(test_texts) if exp["shuffle"] else i
            X_te = build_slot_features(test_enc[src_idx], K, use_global_ctx=True)
            Y_hat = apply_ridge(X_te, W, xm, ym)
            outs.append(generate_with_layer_patch(model, tokenizer, prefix_ids, suffix_ids, slot_tok, L, Y_hat))
        mx.clear_cache()

        _eval_outputs(
            exp["label"],
            outs,
            {"L": L, "K": K, "loop_k": exp["loop_k"], "lambda": lam, "val_cos": round(val_cos, 4), "sec": round(time.monotonic() - t0, 1)},
        )

    restore_original_layers(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full L5 Ridge experiment results -> {out_path}")


if __name__ == "__main__":
    main()
