import json


def load_classes_map():
    with open("app/utils/mappers/class_idx_to_species_id.json") as f:
        class_idx_to_species = json.loads(f.read())
    return class_idx_to_species


def load_species_map():
    with open("app/utils/mappers/plantnet300K_species_id_2_name.json") as f:
        species_id_to_name = json.loads(f.read())
    return species_id_to_name
