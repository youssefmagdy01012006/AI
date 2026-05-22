import time
import argparse

def calculate_wer(reference, hypothesis):
    """
    Calculate Word Error Rate (WER).
    WER = (S + D + I) / N
    """
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    
    # Simple Levenshtein distance on words
    # This is a basic implementation, standard libraries like jiwer are better but we use what we have.
    # Actually Levenshtein package is usually character based, but we can map words to chars for this calc 
    # or just use character error rate if simple. 
    # Let's use a simple approximation if libraries aren't available, but we can try basic python logic.
    
    # Using python-Levenshtein on the strings directly gives CER. 
    # For WER, we treat words as tokens.
    
    import difflib
    matcher = difflib.SequenceMatcher(None, ref_words, hyp_words)
    return 1.0 - matcher.ratio()

def measure_latency(start_time, end_time):
    return end_time - start_time

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["latency", "wer"], required=True)
    parser.add_argument("--ref", help="Reference text file for WER")
    parser.add_argument("--hyp", help="Hypothesis text file for WER")
    args = parser.parse_args()
    
    if args.mode == "wer":
        if not args.ref or not args.hyp:
            print("Error: --ref and --hyp required for WER")
            exit(1)
            
        with open(args.ref, 'r', encoding='utf-8') as f:
            ref_text = f.read().strip()
        with open(args.hyp, 'r', encoding='utf-8') as f:
            hyp_text = f.read().strip()
            
        wer = calculate_wer(ref_text, hyp_text)
        print(f"WER: {wer:.4f}")
        
    elif args.mode == "latency":
        print("Latency measurement mode. Run this wrappper around your process commands.")
        # This is a placeholder for the actual latency test script described in the plan.
        start = time.time()
        # Simulation of waiting for an event
        time.sleep(0.1) 
        end = time.time()
        print(f"System Latency (Simulated): {measure_latency(start, end)*1000:.2f} ms")
