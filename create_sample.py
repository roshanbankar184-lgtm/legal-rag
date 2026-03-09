from fpdf import FPDF
import os

os.makedirs('sample_docs', exist_ok=True)

pdf = FPDF()
pdf.add_page()
pdf.set_font('Helvetica', size=12)

lines = [
    'LEGAL SERVICE AGREEMENT',
    '',
    'This Agreement is entered into as of January 1, 2025.',
    'PARTIES:',
    'Client: John Doe, 123 Main St, New York, NY 10001',
    'Service Provider: LexCorp Legal Services Inc.',
    '',
    'SERVICES:',
    'Provider agrees to deliver legal consulting services,',
    'contract review, compliance advisory, and documentation.',
    '',
    'PAYMENT TERMS:',
    'Client agrees to pay 5000 USD per month.',
    'Late payments incur a 2 percent monthly penalty.',
    '',
    'TERMINATION:',
    'Either party may terminate with 30 days written notice.',
    'Immediate termination allowed in case of material breach.',
    '',
    'LIABILITY:',
    'Total liability is capped at 3 months of service fees.',
    '',
    'GOVERNING LAW:',
    'This agreement is governed by the laws of New York State.',
]

for line in lines:
    pdf.cell(200, 10, txt=line, ln=True)

pdf.output('sample_docs/contract.pdf')
print('PDF created successfully!')