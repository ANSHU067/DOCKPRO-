import re
from config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS


def chunk_text(
    text: str,
    size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[str]:
    """
    Chunks text by targeting sentence boundaries while respecting size and overlap parameters.
    This preserves text readability and semantic structure.
    """
    if not text or not text.strip():
        return []
        
    # Split text into sentences using simple regex
    raw_sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in raw_sentences if s.strip()]
    
    chunks = []
    current_chunk = []
    current_words_count = 0
    
    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue
            
        # If a single sentence is longer than the size limit, split it by words
        if len(words) > size:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_words_count = 0
            
            step = max(1, size - overlap)
            for start in range(0, len(words), step):
                window = words[start:start + size]
                chunks.append(" ".join(window))
            continue
            
        # If adding the sentence exceeds size, flush the current chunk and start a new one
        if current_words_count + len(words) > size:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
            
            # Form overlap using the trailing sentences of the flushed chunk
            overlap_chunk = []
            overlap_count = 0
            for prev_sentence in reversed(current_chunk):
                prev_words = prev_sentence.split()
                if overlap_count + len(prev_words) <= overlap:
                    overlap_chunk.insert(0, prev_sentence)
                    overlap_count += len(prev_words)
                else:
                    break
            current_chunk = overlap_chunk + [sentence]
            current_words_count = overlap_count + len(words)
        else:
            current_chunk.append(sentence)
            current_words_count += len(words)
            
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        
    return chunks


if __name__ == "__main__":
    sample = (
        "Sentence one is simple. Sentence two has a bit more detail to it. "
        "Sentence three is extremely short. Sentence four is just a test."
    )
    pieces = chunk_text(sample, size=15, overlap=5)

    print(f"{len(pieces)} chunks from sample (size=15, overlap=5):")
    for i, piece in enumerate(pieces, 1):
        print(f"chunk {i}: {piece}")

        