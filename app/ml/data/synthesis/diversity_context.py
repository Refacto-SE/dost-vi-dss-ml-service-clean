"""Context generation for injecting diversity into synthetic proposals."""

import random

# Sector-keyed pools of random variables
SECTOR_POOLS: dict[str, dict] = {
    "Food Processing": {
        "products": [
            "dried mango",
            "organic vinegar",
            "muscovado sugar",
            "banana chips",
            "smoked fish",
            "bottled sardines",
            "fruit jams",
            "peanut butter",
            "cured meat",
        ],
        "equipment": [
            "commercial blender",
            "vacuum sealer",
            "industrial oven",
            "meat grinder",
            "pasteurizer",
            "dehydrator",
        ],
        "raw_materials": [
            "raw fruits",
            "fresh catch",
            "raw sugar",
            "spices",
            "packaging materials",
            "meat cuts",
        ],
    },
    "Agriculture/Marine/Aquaculture": {
        "products": [
            "tilapia fingerlings",
            "seaweed",
            "organic fertilizer",
            "processed feed",
            "oyster mushrooms",
            "prawns",
        ],
        "equipment": [
            "water pump",
            "aerator",
            "feed mixer",
            "solar dryer",
            "hatchery tanks",
        ],
        "raw_materials": [
            "fish feed",
            "seeds",
            "organic waste",
            "seaweed seedlings",
            "fingerlings",
        ],
    },
    "Pharmaceuticals": {
        "products": [
            "herbal supplements",
            "essential oils",
            "medicinal tea",
            "multivitamins",
            "ointments",
            "syrups",
        ],
        "equipment": [
            "extractor",
            "pill press",
            "mixing vats",
            "distillation unit",
            "sterilizer",
        ],
        "raw_materials": [
            "medicinal herbs",
            "base oils",
            "empty capsules",
            "bottles",
            "alcohol",
        ],
    },
    "Fabricated Metals": {
        "products": [
            "steel gates",
            "window grills",
            "farm implements",
            "metal scaffolding",
            "custom brackets",
        ],
        "equipment": [
            "welding machine",
            "plasma cutter",
            "metal bender",
            "grinder",
            "drill press",
        ],
        "raw_materials": [
            "steel sheets",
            "iron bars",
            "welding rods",
            "paint",
            "scrap metal",
        ],
    },
    "Furniture": {
        "products": [
            "bamboo chairs",
            "wooden tables",
            "rattan cabinets",
            "upholstered sofas",
            "school desks",
        ],
        "equipment": ["wood lathe", "table saw", "sander", "air compressor", "planer"],
        "raw_materials": ["lumber", "bamboo", "rattan", "varnish", "fabric", "foam"],
    },
    "Metals & Engineering": {
        "products": [
            "machine parts",
            "gears",
            "industrial brackets",
            "custom tools",
            "conveyor belts",
        ],
        "equipment": ["CNC machine", "lathe", "milling machine", "hydraulic press"],
        "raw_materials": [
            "aluminum stock",
            "steel blocks",
            "lubricants",
            "cutting fluids",
        ],
    },
    "Chemicals": {
        "products": [
            "dishwashing liquid",
            "fabric conditioner",
            "industrial cleaner",
            "liquid soap",
            "disinfectant",
        ],
        "equipment": [
            "industrial mixer",
            "filling machine",
            "pH meter",
            "storage vats",
        ],
        "raw_materials": [
            "surfactants",
            "essential oils",
            "colorants",
            "plastic bottles",
            "base chemicals",
        ],
    },
    "Crop & Animal": {
        "products": ["poultry", "swine", "rice", "corn", "vegetables", "eggs"],
        "equipment": [
            "incubator",
            "tractor",
            "harvester",
            "irrigation system",
            "feed mill",
        ],
        "raw_materials": ["animal feed", "fertilizer", "seeds", "vaccines"],
    },
    "Gifts, Decors, Handicraft": {
        "products": [
            "woven baskets",
            "shell crafts",
            "wood carvings",
            "beaded jewelry",
            "native bags",
        ],
        "equipment": [
            "sewing machine",
            "glue gun",
            "small hand tools",
            "polishing machine",
        ],
        "raw_materials": ["abaca fibers", "shells", "wood scraps", "beads", "leather"],
    },
    "Other Industries": {
        "products": [
            "generic consumer goods",
            "packaging boxes",
            "recycled plastics",
            "textiles",
        ],
        "equipment": ["molding machine", "cutting press", "industrial sewing machine"],
        "raw_materials": [
            "plastic pellets",
            "cardboard",
            "fabric rolls",
            "recycled materials",
        ],
    },
}

# Real or representative barangays and municipalities in Western Visayas
BARANGAYS = [
    "Poblacion",
    "San Jose",
    "San Roque",
    "San Isidro",
    "Santo Niño",
    "Bakhaw",
    "Tabuc Suba",
    "Jaro",
    "Mandurriao",
    "Molo",
    "Lapuz",
    "Arevalo",
    "La Paz",
    "Bo. Obrero",
    "Tanza",
    "Balabago",
    "Bito-on",
    "Buhang",
    "Buntatala",
    "Camalig",
]

MUNICIPALITIES = [
    "Iloilo City",
    "Bacolod City",
    "Roxas City",
    "Kalibo",
    "San Jose de Buenavista",
    "Jordan",
    "Oton",
    "Tigbauan",
    "Guimbal",
    "Miagao",
    "Pavia",
    "Santa Barbara",
    "Cabatuan",
    "Janiuay",
    "Pototan",
]

PROBLEMS = [
    "manual production process leading to low output capacity",
    "inconsistent product quality due to outdated equipment",
    "high spoilage rate from inadequate packaging",
    "inability to meet growing customer demand during peak seasons",
    "inefficient material handling causing high production costs",
    "lack of proper storage facilities affecting raw material quality",
    "frequent equipment breakdown causing operational delays",
    "poor product presentation limiting market expansion",
    "labor-intensive processes causing worker fatigue and slow turnaround",
    "difficulty in securing large orders due to limited production volume",
]


def sample_context(sector: str, rng: random.Random) -> dict:
    """Return a per-row context dict for diversity injection."""
    # Fallback to Food Processing if sector not explicitly mapped or is unknown
    pool = SECTOR_POOLS.get(sector, SECTOR_POOLS["Food Processing"])

    return {
        "sector": sector,
        "product_name": rng.choice(pool["products"]),
        "barangay": rng.choice(BARANGAYS),
        "municipality": rng.choice(MUNICIPALITIES),
        "equipment_type": rng.choice(pool["equipment"]),
        "raw_material": rng.choice(pool["raw_materials"]),
        "worker_count": rng.randint(1, 8),
        "specific_problem": rng.choice(PROBLEMS),
    }
