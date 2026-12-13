def argmax_predictions(frame,scores,ids):
    grouped={}
    for row,score in zip(frame[['chat_id','candidate']].itertuples(index=False),scores):
        if row.chat_id not in grouped or score>grouped[row.chat_id][0]: grouped[row.chat_id]=(float(score),row.candidate)
    return [grouped[id][1] for id in ids]
