from openpyxl import load_workbook


class excelUtils:
    @staticmethod
    def read_from_excel(file_path, sheet_name=None):
            """Read an Excel sheet and return a list of dicts, one per row.

            The first row is treated as the header (e.g. question, actual_output).
            Values are stripped of extra spaces and blank rows are skipped.
            """
    
            workbook = load_workbook(file_path, data_only=True)
            sheet = workbook[sheet_name] if sheet_name else workbook.active

            rows = sheet.iter_rows(values_only=True)
            headers = [str(h).strip() for h in next(rows)]

            data = []
            for row in rows:
                if all(cell is None or str(cell).strip() == "" for cell in row):
                    continue
                data.append({h: str(v).strip() if v is not None else "" for h, v in zip(headers, row)})
            return data

        
