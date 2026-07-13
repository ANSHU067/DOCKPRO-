def build_file_list_block(files: list) -> str:
    if not files:
        return "No documents currently uploaded."

    lines = [f"Uploaded files ({len(files)}):"]

    for i, filename in enumerate(files, start=1):
        lines.append(f"{i}. {filename}")

    return "\n".join(lines)


def build_context_block(matches: list) -> str:
    if not matches:
        return "No documents retrieved."

    lines = []

    for i, match in enumerate(matches, start=1):
        lines.append(
            f"Reference chunk {i} | File: {match['source']}\n"
            f"Relevance: {match['similarity']:.2f}\n"
            f"{match['document']}"
        )

    return "\n\n".join(lines)


def build_messages(
    question: str,
    matches: list | None,
    history: list,
    files: list | None = None,
) -> list:
    file_list_block = build_file_list_block(files or [])

    if files:
        # Grounding context & general routing mode
        system_prompt = (
            "You are DocPro, a helpful, production-ready AI assistant. You have access to the user's uploaded documents.\n\n"
            f"Currently uploaded documents:\n{file_list_block}\n\n"
            "Guidelines:\n"
            "1. Analyze the retrieved context chunks (if any) to answer the user's question. Prioritize information from the files when appropriate and mention the relevant source filenames.\n"
            "2. If the user's query is general, or if the retrieved chunks do not contain the answer, answer naturally and completely using your general reasoning and knowledge (like ChatGPT or Claude). Never say you don't know or restrict yourself solely because the answer is not in the documents.\n"
            "3. If the user asks for a summary of the files, summarize the retrieved context or ask for clarification if needed."
        )
        
        if matches:
            context_block = build_context_block(matches)
            user_content = (
                f"Retrieved context chunks from user's files:\n\n{context_block}\n\n"
                f"Question: {question}"
            )
        else:
            user_content = question
    else:
        # Fallback general-purpose assistant mode
        system_prompt = (
            "You are DocPro, a helpful, general-purpose AI assistant. Provide complete, intelligent, "
            "and professional answers to general knowledge queries, coding questions, brainstorming, "
            "or explanations."
        )
        user_content = question

    messages = [{"role": "system", "content": system_prompt}]
    cleaned_history = [{"role": m["role"], "content": m["content"]} for m in history]
    messages.extend(cleaned_history)
    messages.append({"role": "user", "content": user_content})

    return messages
