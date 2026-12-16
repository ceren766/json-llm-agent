# json-llm-agent

Bir LLM'den her adımda **kesin JSON çıktısı** isteyen, bozuk çıktıda ve API hatalarında **otomatik olarak tekrar deneyen** küçük bir ajan döngüsü. Tek dosyadan oluşur ve yalnızca Python'un standart kütüphanesini kullanır.

## Özellikler

- **JSON zorlama:** Model her adımda `thought`, `action`, `args` ve `answer` alanlarından oluşan tek bir JSON nesnesi döndürür. ```` ```json ```` bloğu içinde gelen yanıtlar da okunur.
- **Format hatasında tekrar deneme:** JSON okunamazsa veya şemaya uymazsa, hatanın ne olduğu modele bildirilip tekrar sorulur (varsayılan olarak 3 kez). Bozuk yanıtlar konuşma geçmişine eklenmez.
- **API hatasında tekrar deneme:** 429, 5xx ve ağ hatalarında bekleme süresi her denemede katlanarak artar. Kalıcı hatalarda (ör. 401) ajan hemen durur.
- **Araç çağırma:** Model araçları çağırır, sonuçlar modele geri iletilir. Araçta oluşan hatalar döngüyü çökertmez, modele sonuç olarak verilir.
- **Adım sınırı:** Ajan sonsuz döngüye girmez (varsayılan en fazla 8 adım).

## Gereksinimler

- Python 3.9+
- Ek paket gerekmez
- Gerçek API ile çalıştırmak için bir Anthropic API anahtarı

## Kullanım

API anahtarı olmadan, senaryolu sahte bir modelle denemek için:

```bash
python json_agent.py --mock "17 * 23 + 100"
```

Gerçek API ile çalıştırmak için:

```bash
export ANTHROPIC_API_KEY="anahtarınız"
python json_agent.py "17 * 23 kaç eder, sonra sonuca 100 ekle"
```

Farklı bir model kullanmak için:

```bash
export AGENT_MODEL="claude-haiku-5-5"
```

### Örnek çıktı (`--mock`)

```
— Adım 1 —
  ✗ Format hatası (deneme 1): Geçersiz JSON: Expecting property name enclosed in double quotes ...
  💭 Önce çarpımı hesaplayayım
  🔧 calculator({'expression': '17 * 23'})
  👀 {'tool': 'calculator', 'ok': True, 'result': '391'}

— Adım 2 —
  💭 100 ekleyeyim
  🔧 calculator({'expression': '391 + 100'})
  👀 {'tool': 'calculator', 'ok': True, 'result': '491'}

— Adım 3 —
  💭 Bitti

✅ Cevap: Sonuç 491.
```

## JSON şeması

```json
{
  "thought": "kısa düşünce",
  "action": "araç adı veya 'final'",
  "args": { "araç argümanları": "..." },
  "answer": "yalnızca action='final' ise dolu, aksi halde null"
}
```

## Yeni araç ekleme

`json_agent.py` dosyasında bir fonksiyon yazın ve onu `TOOLS` sözlüğüne ekleyin. Açıklama sistem istemine otomatik olarak eklenir:

```python
def tool_reverse(text: str) -> str:
    return text[::-1]

TOOLS["reverse"] = {
    "fn": tool_reverse,
    "description": "Metni ters çevirir. args: {\"text\": \"merhaba\"}",
}
```

## Başka bir sağlayıcı kullanma

Mesaj listesini alıp modelin metin yanıtını döndüren herhangi bir fonksiyon kullanılabilir. OpenAI, Ollama veya başka bir sağlayıcıya geçmek için yalnızca `call_anthropic` fonksiyonunu değiştirmeniz yeterlidir. Tekrar denenebilir hatalarda bu fonksiyonun `APIError` fırlatması gerekir.

## Ayarlar

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `MAX_STEPS` | 8 | Ajanın atabileceği en fazla adım sayısı |
| `MAX_FORMAT_RETRIES` | 3 | Bozuk JSON için adım başına tekrar sayısı |
| `MAX_API_RETRIES` | 4 | Ağ/API hataları için tekrar sayısı |

## Güvenlik notu

API anahtarınızı koda veya repoya eklemeyin. Script anahtarı yalnızca `ANTHROPIC_API_KEY` ortam değişkeninden okur.
