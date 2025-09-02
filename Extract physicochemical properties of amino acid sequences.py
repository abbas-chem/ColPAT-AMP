import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from modlamp.descriptors import GlobalDescriptor
from peptides import Peptide
import Bio


VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")

AA_VOLUMES = {
    'A': 88.6, 'C': 108.5, 'D': 111.1, 'E': 138.4, 'F': 189.9,
    'G': 60.1, 'H': 153.2, 'I': 166.7, 'K': 168.6, 'L': 166.7,
    'M': 162.9, 'N': 114.1, 'P': 112.7, 'Q': 143.8, 'R': 173.4,
    'S': 89.0, 'T': 116.1, 'V': 140.0, 'W': 227.8, 'Y': 193.6
}

def calculate_molecular_volume(sequence: str) -> float:
    sequence = sequence.upper()
    if not set(sequence).issubset(VALID_AMINO_ACIDS):
        raise ValueError(f"Invalid amino acids in sequence: {sequence}")
    return sum(AA_VOLUMES[aa] for aa in sequence)


input_file = 'combined_shuffled_dataset_seq.csv'
df = pd.read_csv(input_file)
sequences = df['sequence']
sequence_ids = df['Sequence_ID']
print("BioPython version:", Bio.__version__)


results = []

for raw_seq, seq_id in zip(sequences, sequence_ids):
    try:
        
        seq = ''.join(filter(lambda aa: aa in VALID_AMINO_ACIDS, raw_seq.strip().upper()))

        if not seq:
            raise ValueError("Empty or invalid sequence after sanitization")

        analysis = ProteinAnalysis(seq)

        mw = analysis.molecular_weight()
        pi = analysis.isoelectric_point()
        gravy = analysis.gravy()
        aromaticity = analysis.aromaticity()
        instability = analysis.instability_index()
        helix, turn, sheet = analysis.secondary_structure_fraction()
        volume = calculate_molecular_volume(seq)
        ExtCoeff_Oxidized = analysis.molar_extinction_coefficient()[1]
        net_charge = analysis.charge_at_pH(7.0)


        results.append({
            'sequence_id': seq_id,
            'sequence': seq,
            'molecular_weight': mw,
            'isoelectric_point': pi,
            'gravy': gravy,
            'aromaticity': aromaticity,
            'instability_index': instability,
            'molecular_volume': volume,
            'ExtCoeff_Oxidized': ExtCoeff_Oxidized,
            'net_charge': net_charge
            
        })

    except Exception as e:
        print(f"Failed on sequence: {raw_seq}, Error: {e}")

# Save to CSV
output_df = pd.DataFrame(results)
output_df.to_csv('combined_shuffled_dataset.csv', index=False)

print("Saved physicochemical property CSV.")
