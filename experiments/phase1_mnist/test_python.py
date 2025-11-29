import os
output_file = os.path.join(os.path.dirname(__file__), 'hello.txt')
with open(output_file, 'w') as f:
    f.write('Python is alive')

