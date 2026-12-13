"""Conservative train-only proposals, exact occurrence provenance and explicitly marked synthetic forms."""
from decimal import Decimal,InvalidOperation
import re

NUMBER=re.compile(r'(?<![\w])\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?')
UNIT=re.compile(r'[ \u00a0\u202f]*(?:тыс(?:яч[аиу]?)?\.?|млн\.?|миллион(?:а|ов)?|[кk](?![а-яa-z])|руб(?:лей|ля|ль)?\.?|₽|р\.(?!\w)|[$€])',re.I)
MONEY=re.compile(r'цен|руб|торг|отда|заб[еи]р|предл|готов|миним|максим|бюджет|прод|куп|ски[нд]|\bза\b|тыс|млн|₽',re.I)
WORDS=r'(?:один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|пятнадцать|двадцать|тридцать|сорок|пятьдесят|сто|двести|триста|пятьсот)'
WORD_PRICE=re.compile(r'(?<!\w)'+WORDS+r'(?:\s+'+WORDS+r')*\s+(?:тысяч[аиу]?|миллион(?:а|ов)?|рублей|рубля|рубль)(?!\w)',re.I)


def same_amount_variants(target):
    """Change rejected strings only. Decimal avoids float rounding and guessed values."""
    match=NUMBER.fullmatch(target.strip())
    multiplier=Decimal(1)
    if match is None:
        match=NUMBER.match(target.strip())
        if match is None:return []
        suffix=target.strip()[match.end():].strip().lower()
        if not suffix or not UNIT.fullmatch(' '+suffix):return []
        if suffix.startswith(('тыс','к','k')):multiplier=Decimal(1000)
        elif suffix.startswith(('млн','миллион')):multiplier=Decimal(1000000)
    digits=''.join(c for c in match.group() if c not in ' \u00a0\u202f').replace(',','.')
    try:value=Decimal(digits)*multiplier
    except InvalidOperation:return []
    if not value.is_finite() or value<=0:return []
    raw=format(value,'f').rstrip('0').rstrip('.') if value!=value.to_integral_value() else str(int(value))
    variants=[raw,raw+' ₽',raw+' рублей']
    if value==value.to_integral_value():
        integer=int(value);variants.append(f'{integer:,}'.replace(',',' '))
        if integer%1000==0:variants.extend([str(integer//1000)+' тыс.',str(integer//1000)+' тысяч'])
    return list(dict.fromkeys(v for v in variants if v!=target))


def proposals(row,natural_prediction=None,max_candidates=16):
    target=row['target'];found={}
    def add(text,kind,priority,occurrence=None,synthetic=False):
        if not isinstance(text,str) or not text or text==target or len(text)>160:return
        if not text.strip():return
        entry=found.setdefault(text,dict(text=text,sources=[],occurrences=[],synthetic=False,priority=priority))
        if kind not in entry['sources']:entry['sources'].append(kind)
        entry['priority']=min(entry['priority'],priority);entry['synthetic'] |= synthetic
        if occurrence is not None and occurrence not in entry['occurrences']:entry['occurrences'].append(occurrence)
    # Model errors are accepted only from actual Final generation, never a reranker.
    if natural_prediction is not None and natural_prediction!=target:
        text=natural_prediction
        if text.strip() and len(text)<=160 and (text.startswith('NONE') or NUMBER.search(text) or WORD_PRICE.search(text) or any(text in m['text'] for m in row['payload'])):
            add(text,'qwen_final_error',0)
    for i,message in enumerate(row['payload']):
        text=message['text'];role='seller' if message['side'] else 'buyer'
        spans=[]
        for match in NUMBER.finditer(text):
            end=match.end();endings=[end]
            while True:
                unit=UNIT.match(text,end)
                if unit is None:break
                end=unit.end();endings.append(end)
            # Dates/phone numbers/counts without negotiation or currency context
            # are not injected as obviously wrong false prices.
            context=text[max(0,match.start()-45):min(len(text),end+45)]
            if len(endings)>1 or MONEY.search(context):
                spans.extend((match.start(),stop) for stop in endings)
        spans.extend(m.span() for m in WORD_PRICE.finditer(text))
        for start,end in spans:
            add(text[start:end],role+'_offer',2 if role=='buyer' else 3,
                dict(message_index=i,start=start,end=end,role=role))
        if target!='NONE':
            start=0
            while True:
                position=text.find(target,start)
                if position<0:break
                end=position+len(target)
                # Nearby punctuation/whitespace and token boundary errors, never arbitrary numbers.
                variants=[(position,min(len(text),end+1)),(max(0,position-1),end)]
                words=list(re.finditer(r'\S+',target))
                if len(words)>1:variants.extend([(position,end-(len(target)-words[-1].start())),(position+words[1].start(),end)])
                if len(target)>2 and any(c.isdigit() for c in target):variants.extend([(position,end-1),(position+1,end)])
                for left,right in variants:
                    if 0<=left<right<=len(text):
                        add(text[left:right],'boundary',4,dict(message_index=i,start=left,end=right,role=role))
                start=position+1
    if target!='NONE':
        add('NONE','missed_price_NONE',1)
        for text in same_amount_variants(target)[:4]:add(text,'equivalent_spelling',5,synthetic=True)
    # Exact reference is deliberately included for DPO reference-margin measurement.
    ranked=sorted(found.values(),key=lambda c:(c['priority'],c['text']))
    ordered=[]
    for source in ('qwen_final_error','missed_price_NONE','buyer_offer','seller_offer','boundary','equivalent_spelling'):
        item=next((c for c in ranked if source in c['sources'] and c not in ordered),None)
        if item is not None and len(ordered)<max_candidates:ordered.append(item)
    ordered += [c for c in ranked if c not in ordered][:max(0,max_candidates-len(ordered))]
    return dict(chosen=target,negatives=ordered)


def negative_type(target,candidate):
    sources=candidate['sources']
    if candidate['text']=='NONE':return 'missed_price_NONE'
    if target=='NONE':return 'false_price'
    if 'boundary' in sources:return 'boundary'
    if 'equivalent_spelling' in sources:return 'equivalent_spelling'
    if 'buyer_offer' in sources:return 'buyer_alternative'
    if 'seller_offer' in sources:return 'seller_offer'
    return 'other_natural_error'
