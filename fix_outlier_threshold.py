with open('pipeline.py') as f:
    content = f.read()

content = content.replace(
    'selector = SelectionAgent(min_trust_threshold=MIN_TRUST_THRESHOLD)',
    '''# Outlier repair is inherently more disruptive — use lower threshold
        threshold = 0.50 if issue_type == "outlier" else MIN_TRUST_THRESHOLD
        selector = SelectionAgent(min_trust_threshold=threshold)'''
)

with open('pipeline.py', 'w') as f:
    f.write(content)
print('Done')
