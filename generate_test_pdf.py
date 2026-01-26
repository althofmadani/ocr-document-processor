import fitz

def create_test_pdf(filename="test_invoice.pdf"):
    doc = fitz.open()
    page = doc.new_page()
    
    # add title
    page.insert_text((50, 50), "INVOICE #12345", fontsize=24, color=(0, 0, 1))
    
    # add body text
    text = """
    Date: 2023-10-27
    To: John Doe
    
    Item                Quantity    Price
    --------------------------------------
    Widget A            2           $10.00
    Widget B            1           $25.00
    
    Total: $45.00
    
    Notes:
    This is a generated PDF file used to verify the OCR workflow.
    The quick brown fox jumps over the lazy dog.
    """
    
    start_y = 100
    for line in text.split('\n'):
        page.insert_text((50, start_y), line, fontsize=12)
        start_y += 15
        
    doc.save(filename)
    print(f"Created {filename}")

if __name__ == "__main__":
    create_test_pdf()
