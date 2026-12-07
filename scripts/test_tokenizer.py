from tokenizers import Tokenizer

tok = Tokenizer.from_file("data/tokenizer.json")
enc = tok.encode("Die Bundesregierung hat die Kraftfahrzeugsteuer erhöht.")
print(enc.tokens, enc.ids)
print(tok.decode(enc.ids))
