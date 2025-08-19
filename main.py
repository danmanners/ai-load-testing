import ollama
import time


def test_cpu_performance(text_inputs, num_runs=5):
    """Test embedding performance using CPU"""
    print(f"\n🔧 Testing CPU performance with {num_runs} runs...")

    # Set Ollama to use CPU (if supported by your Ollama setup)
    times = []
    load = ollama.embed(
        model="hf.co/Qwen/Qwen3-Embedding-8B-GGUF:Q6_K",
        input=["loading"],
        keep_alive=10,
        options={"num_gpu": 0},  # Force CPU usage
    )

    for i in range(num_runs):
        start_time = time.time()
        response = ollama.embed(
            model="hf.co/Qwen/Qwen3-Embedding-8B-GGUF:Q6_K",
            input=text_inputs,
            options={"num_gpu": 0},  # Force CPU usage
        )
        end_time = time.time()

        elapsed = end_time - start_time
        times.append(elapsed)
        print(f"  Run {i+1}: {elapsed:.3f}s")

    avg_time = sum(times) / len(times)
    print(f"  Average CPU time: {avg_time:.3f}s")
    return avg_time, times


def test_gpu_performance(text_inputs, num_runs=5):
    """Test embedding performance using GPU"""
    print(f"\n🚀 Testing GPU performance with {num_runs} runs...")

    times = []
    load = ollama.embed(
        model="hf.co/Qwen/Qwen3-Embedding-8B-GGUF:Q6_K",
        input=["loading"],
        keep_alive=10,
        options={"num_gpu": -1},  # Use all available GPUs
    )
    for i in range(num_runs):
        start_time = time.time()
        response = ollama.embed(
            model="hf.co/Qwen/Qwen3-Embedding-8B-GGUF:Q6_K",
            input=text_inputs,
            options={"num_gpu": -1},  # Use all available GPUs
        )
        end_time = time.time()

        elapsed = end_time - start_time
        times.append(elapsed)
        print(f"  Run {i+1}: {elapsed:.3f}s")

    avg_time = sum(times) / len(times)
    print(f"  Average GPU time: {avg_time:.3f}s")
    return avg_time, times


def compare_performance(text_inputs):
    """Compare CPU vs GPU performance"""
    print("=" * 60)
    print("🏁 PERFORMANCE COMPARISON: CPU vs GPU")
    print("=" * 60)

    # Test GPU
    gpu_avg, gpu_times = test_gpu_performance(text_inputs)

    # Test CPU
    cpu_avg, cpu_times = test_cpu_performance(text_inputs)

    # Calculate speedup
    speedup = cpu_avg / gpu_avg if gpu_avg > 0 else 0

    print("\n" + "=" * 60)
    print("📊 RESULTS SUMMARY")
    print("=" * 60)
    print(f"CPU Average Time:  {cpu_avg:.3f}s")
    print(f"GPU Average Time:  {gpu_avg:.3f}s")
    print(f"GPU Speedup:       {speedup:.2f}x")

    if speedup > 1:
        print(f"🎉 GPU is {speedup:.2f}x faster than CPU!")
    elif speedup < 1 and speedup > 0:
        print(f"⚠️  CPU is {1/speedup:.2f}x faster than GPU")
    else:
        print("❌ Unable to calculate speedup")

    return {
        "cpu_avg": cpu_avg,
        "gpu_avg": gpu_avg,
        "speedup": speedup,
        "cpu_times": cpu_times,
        "gpu_times": gpu_times,
    }


# Original embedding examples
print("🔍 Basic embedding examples:")
text_input = "The sky is blue because of Rayleigh scattering."
response = ollama.embed(
    model="hf.co/Qwen/Qwen3-Embedding-8B-GGUF:Q6_K", input=text_input
)
embedding = response.embeddings
print(f"Single embedding: {embedding[0][:5]}... (length: {len(embedding[0])})")

# Test data for performance comparison
test_texts = [
    """
The rain in Aethelgard was a persistent, grey lament. It wasn't a storm, not truly, just a constant drizzle that clung to everything – the moss-covered stones of the keep, the worn leather of Gareth's armor, even the very thoughts of the men. Gareth, a knight of the Northmark, wasn't a man for lament. He was a man for action, for steel, for upholding the ancient oaths sworn by his ancestors. But lately, action was scarce. The King was preoccupied with the endless squabbles of the southern lords, the coffers were dwindling, and the shadow of the Serpent Cult, a fanatical group devoted to a forgotten, destructive deity, had begun to lengthen across the land.
His current task, a seemingly insignificant one, was to investigate reports of livestock disappearing from the small village of Oakhaven. Farmers whispered of nightmares, of a chilling silence broken only by the rustling of unseen things in the surrounding woods. Gareth, accompanied by Elara, a tracker renowned for her uncanny ability to follow the faintest of trails, began their investigation. Elara, a woman carved from granite and quiet determination, moved with a grace that belied her strength. She spoke little, preferring to observe, to *feel* the land. 
“The scent is… distorted,” she murmured, kneeling beside a churned patch of earth. “Not simply the scent of a wolf, or a bear. There's something else… something *wrong*.” Gareth recognized the urgency in her voice. This wasn't a simple hunting accident. 
They followed the trail, winding through ancient forests, across treacherous boglands, and finally, to a clearing dominated by a crumbling stone circle. The stones, worn smooth by centuries of rain and neglect, radiated an unsettling energy. At the center of the circle lay the skeletal remains of a young shepherd, clutching a small, intricately carved bone amulet. The amulet pulsed with a faint, sickly green light.
“This is it,” Elara said, her voice hushed. “The Serpent Cult is here. They're not just taking livestock; they're conducting rituals.”
Suddenly, the air thickened, and a voice, cold and ancient, echoed through the clearing. “You trespass where you do not belong, knight. This place belongs to the Serpent, to the promise of oblivion.”  Figures emerged from the shadows - robed and masked, their faces hidden, their eyes gleaming with a terrifying fanaticism. They moved with unnatural speed and precision, wielding wickedly curved blades.
Gareth, a veteran of countless battles, felt a cold dread creep into his heart. This wasn't a simple skirmish; it was a deliberate, orchestrated assault. He drew his sword, the steel gleaming in the rain, and charged into the fray, a whirlwind of steel and fury.  The fight was brutal, desperate. He felled several cultists, but they were relentless, driven by a zealous devotion. Elara, using her knowledge of the terrain, orchestrated a diversion, drawing the cultists away from Gareth.  Just when it seemed Gareth would be overwhelmed, a blinding flash of light erupted from the amulet in the center of the circle, and the cultists recoiled in terror. The green light intensified, revealing a glimpse of a monstrous form – a serpentine entity, ancient and malevolent, writhing within the stones.  The fight was far from over; it had only just begun.  The fate of Aethelgard, perhaps even the realm, hung in the balance, resting on the shoulders of a weary knight and a silent tracker.
""",
    """
The year is 2347.  Nova Prime, the last bastion of humanity on a ravaged Earth, was a city built on desperation and recycled dreams. Rain, perpetually laced with metallic dust, fell constantly, a grim reminder of the Cataclysm – the event that had shattered the planet and driven humanity underground.  Kai, a 'Salvager,' spent his days scavenging through the ruins of Old Earth, searching for parts, resources, and anything that could keep his small community, 'The Crucible,' functioning.  He wasn't a hero; he was a survivor.  His life was a monotonous cycle of risk and reward, of finding enough to eat and avoiding the brutal gangs known as the 'Rust Reavers.' 
He worked alongside Anya, a brilliant engineer, capable of coaxing life back into ancient machinery. Anya was a stark contrast to Kai's grim pragmatism - she held onto a stubborn belief in a better future, a future she painstakingly built with salvaged tech. Their partnership was born from necessity, but it had evolved into something deeper, a shared understanding forged in the crucible of hardship. 
They were tracking a signal, a faint, intermittent burst of energy emanating from the 'Core Zone,' the heavily guarded heart of the city. The Core Zone housed the last functioning AI, 'Chronos,' believed to possess critical data about the Cataclysm and a potential solution to the dwindling energy reserves.  However, accessing Chronos was a near-impossible task, protected by layers of automated defense systems and, of course, the heavily armed 'Guardians,' the ruling force of Nova Prime.
Their investigation led them into the forgotten underlevels of the city, a labyrinth of collapsed infrastructure and forgotten technology. The air was thick with the stench of decay and the hum of malfunctioning machinery. They encountered 'Echoes' - remnants of the old world, holographic projections of people caught in the moments of their final deaths, reliving their last desperate seconds. These weren't just visual projections; they could interact, briefly, creating a terrifyingly real illusion of the past. 
One Echo, a young woman named Lyra, screamed for help, repeatedly pleading for someone to end her suffering. Kai, struggling with the emotional weight of these encounters, almost succumbed to despair.  Anya, with her unwavering logic, managed to ground him, explaining that the Echoes were simply reflections of trauma, not active entities. 
They discovered a hidden research facility, abandoned decades ago, where scientists had been experimenting with a radical energy source - 'Null-Flux.' Null-Flux was the source of the energy signature they were tracking, but it was also the cause of the Cataclysm. A catastrophic experiment had unleashed a wave of destructive energy that ravaged the Earth. The facility was a testament to humanity's hubris, a monument to its ambition gone horribly wrong.
Inside, they found a single operative, Silas, a man who had been trapped in the facility for over fifty years, sustained by a life support system powered by a dwindling supply of Null-Flux. Silas revealed that the experiment wasn't an accident; it was intentionally sabotaged by a faction within the government, fearing the destructive potential of Null-Flux. The data he possessed could expose the truth, but it could also unleash chaos.  Silas offered them a choice: to remain in the dark, or to risk everything.
""",
    """
The salt spray of the Cerulean Sea stung Captain Silas Blackwood's face as he gripped the helm of the 'Serpent's Kiss,' a battered brigantine that had seen better days. The year was 1788, and he was hunting a ghost - a legend whispered amongst the sailors of the Outer Isles: the kraken of Aethel's Maw. Aethel's Maw was a treacherous stretch of coastline known for its relentless storms and jagged reefs.  It was said that the kraken wasn't merely a beast; it was a manifestation of the sea's fury, a creature born of centuries of suffering and loss. 
Silas was a man haunted by his past. His brother, Thomas, had vanished at sea five years prior, lost to the same waters.  He'd vowed to find out what happened, believing that the official explanation – a rogue wave – was a lie. He wasn't a noble hero; he was a grizzled, cynical sailor, fueled by grief and a stubborn refusal to accept defeat. His first mate, Finn, was a young man brimming with idealism and an almost unnerving optimism. Finn was the stark contrast to Silas's pessimism, a young man full of faith and a thirst for adventure.
The rumors of the kraken had intensified after a series of disappearances – ships swallowed whole by the sea, sailors vanishing without a trace.  The local villagers, a superstitious lot, offered Silas a hefty reward if he could prove the existence of the beast and, perhaps more importantly, bring closure to their fears. 
Silas and his crew, a motley assortment of hardened sailors and desperate men, began their investigation, meticulously charting the currents, analyzing the weather patterns, and searching for any sign of the beast. They discovered an ancient, submerged temple, dedicated to a forgotten sea god. The temple was covered in strange symbols and carvings, hinting at a dark history and a powerful, malevolent force. 
As they explored the temple, they encountered spectral figures – the echoes of sailors who had perished within its walls. These weren't just visual apparitions; they could speak, urging them to leave, warning them of the dangers that lay ahead.  Silas, initially skeptical, began to experience unsettling visions, glimpses of a monstrous form lurking in the depths.  He realized that the rumors were true— the kraken was real, and it was far more than just a creature of myth.
Their investigation led them to a hidden cave, filled with bioluminescent algae and strange, unsettling formations. Inside the cave, they found a massive, pulsating organ – the source of the kraken's immense power. It was connected to a network of underwater tunnels, leading to a vast, unexplored abyss.  As they attempted to disable the organ, they were attacked by a swarm of monstrous creatures – giant squid, monstrous crabs, and other horrors from the deep.
Silas, drawing upon his years of experience, led the crew in a desperate battle, utilizing every weapon and tactic at their disposal.  He realized that the kraken wasn't merely a beast; it was a guardian, protecting something far more sinister—a gateway to another dimension.  The fate of the Outer Isles, perhaps even the world, hung in the balance, dependent on the courage and skill of a grizzled captain and his crew.
""",
    """
The year is 2142.  Neo-Tokyo was a city of towering chrome and neon, a concrete jungle choked by perpetual rain and holographic advertisements. Kai, a 'Data Runner,' spent his days navigating the city's intricate network of information streams, smuggling data, hacking systems, and dodging the omnipresent surveillance of the 'Zenith Corporation,' the entity that effectively controlled every aspect of life. He wasn't a hero; he was a survivor, existing on the fringes of society, constantly one step ahead of the law. 
His partner, Rina, was a brilliant programmer, capable of manipulating the city's digital infrastructure with breathtaking speed and precision. Rina was a staunch believer in freedom and rebellion, driven by a desire to dismantle the Zenith Corporation's oppressive control. She was the heart of their operation, the brains behind their daring exploits. 
They were tracking a series of encrypted transmissions, originating from a derelict AI construct known as 'Echo,' believed to hold the key to a revolutionary technology – 'Chronosync,' a system that allowed for instantaneous data transfer across vast distances. Chronosync was considered a threat by the Zenith Corporation, as it could bypass their surveillance network and disrupt their control over information. 
Their investigation led them into the 'Lower Levels,' the forgotten underbelly of Neo-Tokyo, a sprawling network of abandoned subway tunnels and forgotten infrastructure. The Lower Levels were a haven for hackers, rebels, and outcasts, a place where the rules of the city didn't apply. The air was thick with the smell of ozone and discarded technology. 
As they navigated the Lower Levels, they encountered 'Ghosts' – digital echoes of past events, replaying in holographic form. These weren't just visual projections; they could interact, allowing them to witness key moments from the city's history. One Ghost, a young woman named Hana, begged them to stop the Zenith Corporation from activating Chronosync, warning them of a catastrophic event.
They discovered a hidden research facility, once operated by the Zenith Corporation, where scientists had been experimenting with 'Neural Resonance' – a technology that allowed for direct communication with the human brain. Neural Resonance was the core technology behind Chronosync. The facility was a testament to the corporation's relentless pursuit of power, a place where human consciousness had been exploited for profit. 
Inside the facility, they found Elias, a former Zenith scientist who had become disillusioned with the corporation's methods and had gone into hiding. Elias revealed that Chronosync wasn't designed for communication; it was designed for control – to implant thoughts and emotions directly into the minds of the population.  He offered them a choice: to destroy Chronosync and risk the Zenith Corporation's wrath, or to use it to fight back. 
The fate of Neo-Tokyo, and perhaps humanity, hinged on their decision.
""",
    """
The planet Xylos was dying. For centuries, the inhabitants, the Sylvans, had lived in harmony with the Great Tree, a colossal organism that served as the source of life and energy for their civilization. But the tree was withering, its light fading, and with it, the Sylvans' civilization was crumbling.  Lira, a young Sylvan warrior, was tasked with a perilous mission: to find the 'Heartseed,' a mythical artifact said to possess the power to heal the Great Tree. 
She wasn't a hero; she was a survivor, one of the few remaining Sylvans willing to risk everything for the sake of their people. Her mentor, Master Theron, was an ancient Sylvan, a repository of knowledge and wisdom, burdened by the weight of their dying world. Theron was a stoic and weathered warrior, and he was the last hope for the people.
Their journey began in the Sunken Glades, a once-vibrant forest now shrouded in perpetual twilight. They encountered corrupted spirits, remnants of Sylvans who had succumbed to the tree's decay, driven mad by the loss of their connection to the Great Tree. The spirits were malevolent and relentless, attacking anyone who dared to venture too close. 
As they travelled, they discovered ancient ruins, remnants of a civilization that had existed before the Sylvans, a civilization that had also relied on the Great Tree. They learned that the tree's decline wasn't a natural phenomenon; it was caused by a parasitic entity – the 'Rootrot,' a dark force that fed on the tree's life force. 
They were accompanied by Kael, a nomadic hunter who had been tracking the Rootrot for years. Kael was a skilled tracker and a formidable warrior, but he was also haunted by a tragic past.  He carried a unique weapon - a bow crafted from the solidified tears of the Great Tree.
They followed a trail of corrupted roots, leading them to the Obsidian Peaks, a range of volcanic mountains where the Rootrot had taken hold.  The mountains were filled with grotesque creatures – mutated Sylvans twisted by the Rootrot's influence, creatures of nightmare.  They battled with the corrupted Sylvans, using their weapons and skills. 
They discovered a hidden temple, built by the ancient civilization to contain the Rootrot. Inside the temple, they found a chamber filled with shimmering crystals – 'Resonance Stones,' which amplified the tree's energy.  However, the chamber was guarded by a massive, sentient Rootrot creature, a colossal mass of twisted roots and pulsating darkness. 
They realized that the Heartseed wasn't an object to be found; it was a state of being – a connection to the tree's core.  The Heartseed was the ability to channel the tree's energy through the connection. Lira, using her warrior skills, and with her newfound connection to the tree, began to channel the tree's energy, creating a wave of light that pushed back the Rootrot. 
The fate of Xylos rested on Lira's strength and courage.
""",
]

# Run performance comparison
if __name__ == "__main__":
    results = compare_performance(test_texts)
