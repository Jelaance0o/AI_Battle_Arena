import { ChatGoogle } from "@langchain/google";
import { ChatCohere } from "@langchain/cohere";
import { ChatGroq } from "@langchain/groq";
import configration from "../config/config.js";

export const geminimodel = new ChatGoogle({
  model: "gemini-3.5-flash-lite",
  apiKey: configration.GEMINI_API_KEY,
});
export const coheremodel = new ChatCohere({
  model: "command-r-08-2024",
  apiKey: configration.COHERE_API_KEY,
});
export const groqmodel = new ChatGroq({
  model: "openai/gpt-oss-120b",
  apiKey: configration.GROQ_API_KEY,
});