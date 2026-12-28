import {readFileSync} from "node:fs";

export function sourceError(entry: {filePath?: string}, text: string, message: string) {
  if (!entry.filePath) return Error(message);
  const lines = readFileSync(entry.filePath,"utf8").split("\n");
  const index = lines.findIndex(line => !line.trimStart().startsWith("#") && line.toLowerCase().includes(text.toLowerCase()));
  const location = entry.filePath + (index < 0 ? "" : ":"+(index+1));
  return Error(location+": "+message);
}
