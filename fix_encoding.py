with open('pipeline.py', encoding='utf-8', errors='replace') as f:
    content = f.read()

content = content.replace(
    '# Outlier repair is inherently more disruptive \x97 use lower threshold',
    '# Outlier repair is inherently more disruptive - use lower threshold'
)

with open('pipeline.py', 'w', encoding='utf-8') as f:
    f.write(content)
print('Done')
